"""Quick processor sanity probe for the dual-branch image pipeline.

Loads the processor from ``paths.models.student`` (configs/paths.yaml),
picks a random page image from the prepared manifest images, and prints
the post-``smart_resize`` sizes plus the resulting ``pixel_values`` shape.

Usage::

    python tools/mini_test.py
    python tools/mini_test.py --model_path /path/to/ckpt --data_glob 'data/manifest/images/**/*.jpg'
"""

from __future__ import annotations

import argparse
import glob
import os
import random as rm
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    from cofe.config import load_paths

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    paths = load_paths()["paths"]
    parser.add_argument(
        "--model_path", default=paths["models"]["student"],
        help="Processor / checkpoint directory (default: paths.models.student).",
    )
    parser.add_argument(
        "--data_glob", default=None,
        help="Glob for sample page images "
             "(default: <paths.data.manifest_dir>/images/**/*.jpg).",
    )
    args = parser.parse_args()

    data_glob = args.data_glob or os.path.join(
        paths["data"]["manifest_dir"], "images", "**", "*.jpg"
    )
    matches = glob.glob(data_glob, recursive=True)
    if not matches:
        print(f"[err] no images match {data_glob} — run scripts/prepare_dataset.py first")
        return 1

    image_file = rm.choice(matches)
    print(image_file)

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    size = getattr(processor.image_processor, "size", None)
    print(size)
    processor.image_processor.size["shortest_edge"] = 448 * 448
    processor.image_processor.size["longest_edge"] = 448 * 448
    print(processor.image_processor.size)

    from PIL import Image

    image = Image.open(image_file).convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "<image>Please describe the image."},
            {"type": "image", "image": image_file},
        ],
    }]
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False)
    print(text)

    inputs = processor(text=text, images=[image], return_tensors="pt")
    print(inputs[1]["pixel_values"].shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
