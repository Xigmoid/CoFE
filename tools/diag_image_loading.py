import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from distill_local import build_messages, DEFAULT_REASONING_PROMPT

from qwen_vl_utils import process_vision_info


def _manifest_default() -> str:
    try:
        from cofe.config import load_paths
        return load_paths()["paths"]["data"]["manifest"]
    except Exception:
        return os.path.join(REPO_ROOT, "data", "manifest.jsonl")


MANIFEST = os.environ.get("MANIFEST", _manifest_default())

def main() -> int:
    if not os.path.isfile(MANIFEST):
        print(f"[err] manifest not found: {MANIFEST}", flush=True)
        return 1

    with open(MANIFEST) as f:
        rec = json.loads(f.readline().strip())

    print("=" * 60)
    print("[1] record.image :", rec.get("image"))
    print("    exists?     :", os.path.isfile(rec.get("image", "")))
    print("    record keys :", list(rec.keys()))

    msgs = build_messages(rec, DEFAULT_REASONING_PROMPT)
    print()
    print("[2] build_messages output (single message):")
    for k, v in msgs[0].items():
        print(f"    {k}: {repr(v)[:160]}{'...' if len(repr(v)) > 160 else ''}")

    for label, conv in (("flat", msgs), ("nested", [msgs])):
        img, vid = process_vision_info(conv)
        n = len(img) if img else 0
        print()
        print(f"[3] process_vision_info({label}):")
        print(f"    image_inputs type={type(img).__name__} len={n}")
        print(f"    video_inputs type={type(vid).__name__} "
              f"len={len(vid) if vid else 0}")
        if img:
            im = img[0]
            print(f"    first image type={type(im).__name__} size={getattr(im, 'size', None)}")
            print(f"    first image mode={getattr(im, 'mode', None)}")

    print()
    print("[4] processor call:")
    from transformers import AutoProcessor

    def _student_model_default() -> str:
        try:
            from cofe.config import load_paths
            return load_paths()["paths"]["models"]["student"]
        except Exception:
            return ""

    proc = AutoProcessor.from_pretrained(
        os.environ.get("STUDENT_MODEL") or _student_model_default(),
        trust_remote_code=True,
    )

    flat = msgs
    text = proc.tokenizer.apply_chat_template(
        flat, tokenize=False, add_generation_prompt=True
    )
    img, _ = process_vision_info(flat)
    if img and not isinstance(img, list):
        img = [img]

    print(f"    text has image tokens: {'<|image_pad|>' in text}")
    print(f"    passing images=  : {type(img).__name__} len={len(img) if img else 0}")
    out = proc(text=[text], images=img, return_tensors="pt", padding=True)
    if isinstance(out, tuple):
        print(out)
        out = out[0]
    print(f"    processor output keys: {list(out.keys())}")
    print(f"    pixel_values present? : {'pixel_values' in out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())