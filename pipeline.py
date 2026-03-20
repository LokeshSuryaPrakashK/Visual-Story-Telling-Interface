"""
pipeline.py  ──  Full Visual Storytelling Pipeline
====================================================
Orchestrates all components:

  1. Load images
  2. ViT-B/16 → CLS token per image  (vit_extractor.py)
  3. Quantum SWAP-test → similarity matrix → narrative order  (quantum_ordering.py)
  4. BLIP → caption each image in the ordered sequence  (story_engine.py)
  5. GPT-2 → per-image descriptions + full story  (story_engine.py)

Returns a structured dict consumed by the Flask app.
"""

import os
import time
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from vit_extractor   import get_cls_tokens
from quantum_ordering import get_narrative_order
from story_engine    import caption_all, generate_descriptions, generate_story, generate_title


def load_images(paths: list[str]) -> list[Image.Image]:
    images = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        img.thumbnail((800, 800), Image.LANCZOS)
        images.append(img)
    return images


def run_pipeline(image_paths: list[str],
                 use_quantum: bool = True) -> dict:
    """
    Full pipeline from image paths to story output.

    Args:
        image_paths : list of file system paths (2–6 images)
        use_quantum : use quantum similarity ordering (default True)

    Returns dict with keys:
        title, captions, descriptions, story,
        order, sim_matrix, method,
        image_filenames, image_count, timing
    """
    if not (2 <= len(image_paths) <= 6):
        raise ValueError("Provide between 2 and 6 images.")

    timing = {}
    filenames = [os.path.basename(p) for p in image_paths]

    # ── 1. Load ────────────────────────────────────────────────
    t0     = time.time()
    images = load_images(image_paths)
    timing["load"] = round(time.time() - t0, 2)
    print(f"[Pipeline] Loaded {len(images)} images in {timing['load']}s")

    # ── 2. ViT feature extraction ──────────────────────────────
    t0 = time.time()
    print("[Pipeline] Extracting ViT-B/16 CLS tokens...")
    cls_tokens = get_cls_tokens(images)
    timing["vit"] = round(time.time() - t0, 2)
    print(f"[Pipeline] ViT done in {timing['vit']}s")

    # ── 3. Quantum ordering ────────────────────────────────────
    t0 = time.time()
    print("[Pipeline] Computing quantum similarity ordering...")
    order, sim_matrix, method = get_narrative_order(
        cls_tokens, use_quantum=use_quantum
    )
    timing["quantum"] = round(time.time() - t0, 2)
    print(f"[Pipeline] Ordering ({method}) done in {timing['quantum']}s → {order}")

    # Reorder everything according to narrative order
    ordered_images    = [images[i]    for i in order]
    ordered_filenames = [filenames[i] for i in order]

    # ── 4. BLIP captioning ─────────────────────────────────────
    t0 = time.time()
    print("[Pipeline] Generating BLIP captions...")
    captions = caption_all(ordered_images)
    timing["blip"] = round(time.time() - t0, 2)
    for i, cap in enumerate(captions):
        print(f"  [{i+1}] {cap}")

    # ── 5. GPT-2 story generation ──────────────────────────────
    t0 = time.time()
    print("[Pipeline] Generating descriptions...")
    descriptions = generate_descriptions(captions)

    print("[Pipeline] Generating story...")
    story = generate_story(captions)

    print("[Pipeline] Generating title...")
    title = generate_title(captions)
    timing["gpt2"] = round(time.time() - t0, 2)

    timing["total"] = round(sum(timing.values()), 2)
    print(f"[Pipeline] Complete in {timing['total']}s")

    # Similarity matrix → JSON-serialisable
    sim_list = sim_matrix.tolist()

    return {
        "title":            title,
        "captions":         captions,
        "descriptions":     descriptions,
        "story":            story,
        "order":            order,
        "sim_matrix":       sim_list,
        "method":           method,
        "image_filenames":  ordered_filenames,
        "image_count":      len(images),
        "timing":           timing,
    }


# ── Standalone test ────────────────────────────────────────────
if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 3:
        print("Usage: python pipeline.py img1.jpg img2.jpg [img3.jpg ...]")
        sys.exit(1)

    result = run_pipeline(sys.argv[1:])

    print(f"\n{'='*60}")
    print(f"TITLE   : {result['title']}")
    print(f"ORDER   : {result['order']}  (method: {result['method']})")
    print(f"{'='*60}")
    for i, (cap, desc) in enumerate(
        zip(result["captions"], result["descriptions"])
    ):
        print(f"\nScene {i+1}:")
        print(f"  Caption     : {cap}")
        print(f"  Description : {desc}")
    print(f"\nSTORY:\n{result['story']}")
    print(f"\nTiming: {result['timing']}")