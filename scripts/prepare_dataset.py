
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cofe.config import add_config_args, parse_with_config, require_paths


from cofe import docqa as eval_doc_qa

def dataset_short_name(data_dir: str) -> str:
    leaf = os.path.basename(os.path.normpath(data_dir)).lower()
    return "infovqa" if "infographic" in leaf else "docvqa"

def list_train_shards(data_dirs, glob_pat: str):
    out = []
    for d in data_dirs:
        if not os.path.isdir(d):
            print(f"[warn] data dir not found: {d}", flush=True)
            continue
        for f in sorted(os.listdir(d)):
            if glob_pat in f and f.endswith(".parquet"):
                out.append((d, os.path.join(d, f)))
    return out

def iter_train_rows(shards, limit=None):
    remaining = limit
    for data_dir, fp in shards:
        table = eval_doc_qa.pq.read_table(fp)
        n = table.num_rows
        if remaining is not None:
            n = min(n, remaining)
        for i in range(n):
            row = table.slice(i, 1).to_pylist()[0]
            yield data_dir, fp, i, row
            if remaining is not None:
                remaining -= 1
                if remaining <= 0:
                    return

def save_resized(image_bytes: bytes, dest: Path, max_side: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with eval_doc_qa.Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        s = min(1.0, max_side / max(w, h))
        if s < 1.0:
            img = img.resize((int(w * s), int(h * s)), eval_doc_qa.Image.BILINEAR)
        img.save(dest, format="JPEG", quality=92)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dirs", nargs="+", required=False, default=None)
    parser.add_argument("--glob", default="train-")
    parser.add_argument("--output-dir", required=False, default=None,
                        help="writes images/ + manifest.jsonl")
    parser.add_argument("--max-side", type=int, default=448,
                        help="pre-resize images so long side <= max-side "
                             "(set to student's training resolution)")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap rows per dataset (debug)")
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/config.yaml', section="prepare")
    require_paths(args, ['data_dirs', 'output_dir'])
    out_dir = Path(args.output_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    shards = list_train_shards(args.data_dirs, args.glob)
    if not shards:
        raise FileNotFoundError(f"No train shards matched in {args.data_dirs}")
    print(f"[data] {len(shards)} shard(s)", flush=True)
    print(f"[img ] saving to {images_dir} with max-side={args.max_side}", flush=True)

    seen_ids: set[tuple[str, str]] = set()
    n_written = 0
    n_skipped_dup = 0
    n_skipped_noimg = 0
    with manifest_path.open("w", encoding="utf-8") as fout:
        for data_dir, shard, row_idx, row in iter_train_rows(shards, limit=args.limit):
            ds = dataset_short_name(data_dir)
            qid = row["questionId"]
            key = (ds, qid)
            if key in seen_ids:
                n_skipped_dup += 1
                continue
            seen_ids.add(key)

            img_field = row.get("image")
            img_bytes = (img_field or {}).get("bytes") if img_field else None
            if not img_bytes:
                n_skipped_noimg += 1
                continue

            image_rel = f"{ds}/{os.path.basename(shard).replace('.parquet', '')}_" \
                        f"{row_idx:05d}_{qid}.jpg"
            image_abs = images_dir / image_rel
            if not image_abs.exists():
                save_resized(img_bytes, image_abs, args.max_side)

            rec = {
                "image": str(image_abs.resolve()),
                "question": row["question"],
                "dataset": ds,
                "questionId": qid,
            }
            gt_list = row.get("answers") or []
            rec["gt_answer"] = gt_list[0] if gt_list else ""
            rec["think"] = ""
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1
            if n_written % 5000 == 0:
                print(f"[progress] {n_written} records written", flush=True)

    print(f"\n[done] written={n_written} "
          f"skipped_dup={n_skipped_dup} skipped_noimg={n_skipped_noimg}", flush=True)
    print(f"[manifest] {manifest_path.resolve()}", flush=True)
    print(f"[images  ] {images_dir.resolve()}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
