"""
vit_extractor.py  ──  ViT-B/16 Feature Extractor
==================================================
Extracts per-image CLS tokens and spatial patch tokens
from Vision Transformer ViT-B/16 (pretrained on ImageNet-21k).

CLS token  (768-dim) → used for quantum similarity ordering
Patch tokens (196×768) → used for BLIP cross-attention context

Uses timm for clean ViT loading and forward hook extraction.
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as T
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_vit_model     = None
_transform     = None


# ═══════════════════════════════════════════════════════════════
#  TRANSFORM
# ═══════════════════════════════════════════════════════════════
def _get_transform():
    global _transform
    if _transform is None:
        _transform = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])
    return _transform


# ═══════════════════════════════════════════════════════════════
#  MODEL LOADING
# ═══════════════════════════════════════════════════════════════
def _load_vit():
    global _vit_model
    if _vit_model is not None:
        return _vit_model

    print("[ViT] Loading ViT-B/16 (ImageNet-21k pretrained)...")
    # vit_base_patch16_224 — standard ViT-B/16
    # pretrained=True loads ImageNet-21k weights via timm
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=True,
        num_classes=0,        # remove classification head
        global_pool="",       # keep all tokens including CLS
    )
    model.eval().to(DEVICE)

    _vit_model = model
    print(f"[ViT] Ready on {DEVICE}. "
          f"Output: CLS(768) + 196 patch tokens(768).")
    return model


# ═══════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def extract_features(image: Image.Image) -> dict:
    """
    Extract ViT features from a single PIL image.

    Returns:
        {
          "cls_token":     torch.Tensor (768,)   — global image representation
          "patch_tokens":  torch.Tensor (196, 768) — spatial patch tokens
          "all_tokens":    torch.Tensor (197, 768) — CLS + all patches
        }
    """
    model     = _load_vit()
    transform = _get_transform()

    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)  # (1, 3, 224, 224)

    # Forward pass — timm ViT with global_pool="" returns (1, 197, 768)
    # Token 0 = CLS token, tokens 1–196 = patch tokens
    all_tokens = model.forward_features(img_tensor)   # (1, 197, 768)
    all_tokens = all_tokens.squeeze(0)                # (197, 768)

    cls_token   = all_tokens[0]        # (768,)
    patch_tokens = all_tokens[1:]      # (196, 768)

    return {
        "cls_token":    cls_token,
        "patch_tokens": patch_tokens,
        "all_tokens":   all_tokens,
    }


@torch.no_grad()
def extract_features_batch(images: list[Image.Image]) -> list[dict]:
    """
    Extract ViT features for a list of PIL images.
    Returns list of feature dicts (one per image).
    """
    model     = _load_vit()
    transform = _get_transform()

    tensors = torch.stack([
        transform(img) for img in images
    ]).to(DEVICE)                           # (N, 3, 224, 224)

    all_tokens = model.forward_features(tensors)  # (N, 197, 768)

    results = []
    for i in range(len(images)):
        toks = all_tokens[i]               # (197, 768)
        results.append({
            "cls_token":    toks[0],       # (768,)
            "patch_tokens": toks[1:],      # (196, 768)
            "all_tokens":   toks,          # (197, 768)
        })
    return results


def get_cls_tokens(images: list[Image.Image]) -> list[torch.Tensor]:
    """Convenience: returns just the CLS tokens as a list of (768,) tensors."""
    feats = extract_features_batch(images)
    return [f["cls_token"] for f in feats]