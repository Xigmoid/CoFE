"""Small helpers shared by the inference / smoke-test entry points."""

from __future__ import annotations

import warnings

from PIL import Image

__all__ = ["build_lo_res_smart", "truncate_for_display", "colour_diff"]


def build_lo_res_smart(processor, image: Image.Image) -> Image.Image:
    """Mirror the training-time smart-path lo-res build (see ``common.py``).

    Probe the processor with the hi-res image alone to get the
    post-``smart_resize`` ``image_grid_thw``, then call
    ``processor.build_low_res_images(...)`` which uses ``token_budget``
    to derive a per-image scale.  Falls back to a fixed 0.5x downsample
    if the smart path isn't available.
    """
    try:
        probe = processor(
            text=[""], images=[image],
            return_tensors="pt", padding=False, truncation=False,
        )
        if isinstance(probe, tuple):
            _text_in, vis_in = probe
        else:
            vis_in = probe
        return processor.build_low_res_images(
            [image], image_grid_thw=vis_in["image_grid_thw"]
        )[0]
    except Exception as e:
        warnings.warn(
            f"smart-path lo-res build failed ({type(e).__name__}: {e}); "
            f"falling back to fixed-ratio _build_low_res_pil(0.5)."
        )
    return processor._build_low_res_pil(
        image, processor.low_res_downsample_ratio
    )


def truncate_for_display(text: str, max_chars: int = 200) -> str:
    """Compact a long string for terminal display."""
    text = text.strip().replace("\n", " ⏎ ")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


def colour_diff(gt: str, pred: str) -> str:
    """Mark characters that differ between gt and pred (very rough).

    Returns a string the same length as the *shorter* input, where ' '
    means "matches" and '✗' means "differs".  Useful for spotting at a
    glance whether a near-miss is in the first char, last char, or
    scattered.
    """
    n = min(len(gt), len(pred))
    return "".join(" " if gt[i] == pred[i] else "✗" for i in range(n))
