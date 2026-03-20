"""
story_engine.py  ──  BLIP Captioning + OpenRouter Story Generation
==================================================================
Step 1 — BLIP (Salesforce/blip-image-captioning-large):
  Generates a detailed caption per image using beam search.
  Conditional captioning with scene-aware prompts.

Step 2 — OpenRouter API via OpenAI SDK:
  Takes ordered captions → generates:
    a) Expanded per-image description (one per image)
    b) Full coherent narrative story
    c) Short evocative title

  OpenRouter gives access to many models (Claude, Gemini, Llama, Mistral…)
  through a single OpenAI-compatible endpoint.

Setup:
  pip install openai
  export OPENROUTER_API_KEY=sk-or-...

  Optionally override the model:
  export OPENROUTER_MODEL=google/gemini-flash-1.5   # default: meta-llama/llama-3.3-8b-instruct:free
"""

import os
import re

import torch
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
)
from openai import OpenAI

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── OpenRouter client ─────────────────────────────────────────
# OpenRouter is OpenAI-API-compatible; we just point base_url at it.
# Model list → https://openrouter.ai/models
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL   = os.environ.get(
    "OPENROUTER_MODEL",
    "arcee-ai/trinity-large-preview:free",   # fast & free tier default
)

_or_client: OpenAI = None  # lazy initialization


def _get_client() -> OpenAI:
    """Lazily initialise the OpenAI client pointed at OpenRouter."""
    global _or_client
    if _or_client is not None:
        return _or_client
    if not OPENROUTER_API_KEY:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set.\n"
            "Get a key at https://openrouter.ai/keys then run:\n"
            "  export OPENROUTER_API_KEY=sk-or-..."
        )
    _or_client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            # Optional but recommended by OpenRouter for analytics
            "HTTP-Referer": "https://github.com/your-repo",
            "X-Title":      "Visual Story Engine",
        },
    )
    return _or_client


def _llm(system: str, user: str, max_tokens: int = 512) -> str:
    """
    Single-turn chat completion via OpenRouter.
    Returns the assistant message text.

    Handles two OpenRouter quirks:
    - Some models (e.g. DeepSeek-R1) return content=None and put output
      in message.reasoning_content / message.reasoning instead.
    - Any model that hits a content filter returns an empty string.
    """
    client = _get_client()
    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )

    choice  = response.choices[0]
    message = choice.message
    content = message.content  # may be None for reasoning models

    # Fallback 1: reasoning models store output in these extra fields
    if not content:
        content = (
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
        )

    # Fallback 2: still empty — surface a useful error with context
    if not content:
        raise RuntimeError(
            f"OpenRouter returned empty content for model '{OPENROUTER_MODEL}'. "
            f"finish_reason={choice.finish_reason!r}. "
            "Try a different model via OPENROUTER_MODEL env var, e.g.:\n"
            "  export OPENROUTER_MODEL=meta-llama/llama-3.3-8b-instruct:free"
        )

    # For reasoning models (DeepSeek-R1, etc.) the think/reasoning step is
    # already isolated in message.reasoning / message.reasoning_content.
    # message.content contains ONLY the final answer — no stripping needed.
    # If you want to display the thinking steps, read those fields separately:
    #   thinking = getattr(message, "reasoning_content", None)
    #              or getattr(message, "reasoning", None)
    
    # Clean up any remaining reasoning artifacts
    content = re.sub(r'^(okay|sure|alright|let me|i need to|first|so,)[^\n]*\n+', '', content, flags=re.IGNORECASE)
    content = re.sub(r'\n+(i hope|let me know|feel free|if you)[^\n]*$', '', content, flags=re.IGNORECASE)
    return content.strip()


# ─── BLIP ──────────────────────────────────────────────────────
_blip_proc  = None
_blip_model = None


def _load_blip():
    global _blip_proc, _blip_model
    if _blip_model is not None:
        return
    print("[BLIP] Loading blip-image-captioning-large...")
    _blip_proc  = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-large"
    )
    _blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-large",
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    _blip_model.eval()
    print("[BLIP] Ready.")


def caption_single(image: Image.Image,
                   scene_idx: int = 0,
                   total: int = 1) -> str:
    """
    Generate a caption for one image.
    scene_idx / total used to build a contextual prompt.
    """
    _load_blip()

    prompts = [
        "a photo of",
        "the scene shows",
        "in this image,",
        "a picture depicting",
    ]
    prompt = prompts[scene_idx % len(prompts)]

    inputs = _blip_proc(
        images=image,
        text=prompt,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        ids = _blip_model.generate(
            **inputs,
            min_length=15,
            max_length=60,
            num_beams=5,
            length_penalty=1.2,
            repetition_penalty=1.3,
            early_stopping=True,
        )

    cap = _blip_proc.decode(ids[0], skip_special_tokens=True)
    for p in prompts:
        cap = re.sub(rf"^{re.escape(p)}\s*", "", cap, flags=re.IGNORECASE)
    return cap.strip().capitalize()


def caption_all(images: list[Image.Image]) -> list[str]:
    """Caption every image in the list."""
    n = len(images)
    return [caption_single(img, i, n) for i, img in enumerate(images)]


# ─── Story generation (OpenRouter) ────────────────────────────

_DESC_SYSTEM = """\
You are a visual storyteller. Expand the given image caption into ONE vivid \
sensory sentence (25-40 words). Rules: output ONLY the sentence — no preamble, \
no reasoning steps, no "Okay", no "The caption says", no labels whatsoever. \
Stay strictly grounded in the caption. Begin writing the sentence immediately."""


def _clean_output(text: str) -> str:
    """Public-facing wrapper — delegates to the central stripper."""
    return _strip_reasoning(text)

# ─── Reasoning-leak stripper ───────────────────────────────────

def _strip_reasoning(text: str) -> str:
    """
    Removes reasoning chain leakage from models that dump their think-aloud
    into message.content instead of message.reasoning_content.

    Strategy (applied in order):
    1. If the model used <think>...</think> tags, take everything AFTER them.
    2. If there are 3+ consecutive reasoning-style paragraphs followed by a
       short final paragraph, take only the last paragraph.
    3. Strip leading filler lines and trailing sign-offs.
    """
    # 1. Explicit <think> / <thinking> block (DeepSeek-R1, Qwen-QwQ, etc.)
    think_match = re.search(
        r'</think(?:ing)?>\s*', text, flags=re.IGNORECASE | re.DOTALL
    )
    if think_match:
        text = text[think_match.end():]

    # 2. Heuristic: long preamble + short final answer
    #    Split on blank lines; if last paragraph is ≤3 sentences and earlier
    #    blocks are much longer, keep only the last paragraph.
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if len(paragraphs) >= 3:
        last = paragraphs[-1]
        rest_len = sum(len(p) for p in paragraphs[:-1])
        # Last paragraph is the short final answer
        if len(last) < 300 and rest_len > len(last) * 2:
            text = last

    # 3. Strip leading filler / reasoning openers (single-line variants)
    text = re.sub(
        r'^(?:okay|sure|alright|right|so|well|hmm|let(?:\'s| me)|'
        r'i(?:\'ll| need to| will| should| must| have to)|'
        r'first(?:,| let\'s| i\'ll)?|now,?)[^\n]*\n+',
        '', text, flags=re.IGNORECASE
    )

    # 4. Strip trailing sign-offs
    text = re.sub(
        r'\n+(?:i hope|let me know|feel free|if you|'
        r'this (?:gives|provides|should)|hope this)[^\n]*$',
        '', text, flags=re.IGNORECASE
    )

    return text.strip()
def generate_descriptions(captions: list[str]) -> list[str]:
    """Expand each BLIP caption into a richer scene description."""
    descs = []
    for i, cap in enumerate(captions):
        user = (
            f"Caption: \"{cap}\"\n"
            f"Write the description sentence now."
        )
        raw = _llm(_DESC_SYSTEM, user, max_tokens=120)
        descs.append(_clean_output(raw))
    return descs


_STORY_SYSTEM = """\
You are a literary short-story writer. Write a single flowing narrative \
paragraph (120-180 words) that weaves the given scenes into one cohesive story \
in the order provided. STRICT RULES — violating any rule is a failure:
- Output ONLY the story paragraph. No "Okay", no reasoning, no scene labels,
  no "Scene 1", no preamble, no closing remarks. Start with the first word of
  the story and end with the last word of the story, nothing else.
- Reference every scene in order without skipping any.
- Use vivid literary prose. No bullet points, no lists.
- Do not invent details not implied by the captions."""


def generate_story(captions: list[str]) -> str:
    """Generate a coherent narrative connecting all scenes in order."""
    scenes = "\n".join(f"Scene {i + 1}: {c}" for i, c in enumerate(captions))
    user   = (
        f"Here are {len(captions)} scenes in narrative order:\n\n"
        f"{scenes}\n\n"
        f"Write the story paragraph now."
    )
    return _clean_output(_llm(_STORY_SYSTEM, user, max_tokens=300))


_TITLE_SYSTEM = """\
You are a creative writing editor. Output ONE evocative story title (2-5 \
words) for the given captions. No punctuation at the end. Output ONLY the \
title — no "Okay", no reasoning, no explanation. Just the title."""


def generate_title(captions: list[str]) -> str:
    """Generate a short evocative title."""
    combined = "; ".join(captions[:3])
    user     = (
        f"Scene captions: {combined}\n\n"
        f"Write the title."
    )
    title = _clean_output(_llm(_TITLE_SYSTEM, user, max_tokens=20))
    # Safety fallback
    title = title.strip().strip('"\'')
    return title if 2 < len(title) < 60 else "A Visual Journey"