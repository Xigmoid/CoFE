"""Parquet / image helpers shared by the data-preparation entry points.

The released snapshot used to import these from a private ``doc_qa``
package; they are collected here so the repository is self-contained.
"""

from __future__ import annotations

import io
from typing import Iterable, Iterator

import pyarrow.parquet as pq
from PIL import Image

__all__ = ["pq", "Image", "list_parquet_files", "iter_rows", "encode_image"]


def list_parquet_files(data_dir: str, pattern: str = "") -> list[str]:
    """Return sorted absolute paths of ``pattern``-matching parquet files."""
    from pathlib import Path

    root = Path(data_dir)
    if not root.is_dir():
        return []
    return sorted(
        str(p) for p in root.iterdir()
        if p.is_file() and p.suffix == ".parquet" and pattern in p.name
    )


def iter_rows(files: Iterable[str], limit: int | None = None) -> Iterator[dict]:
    """Yield ``{file, row_idx, row}`` for every row of ``files``."""
    remaining = limit
    for fp in files:
        table = pq.read_table(fp)
        n = table.num_rows
        if remaining is not None:
            n = min(n, remaining)
        for i in range(n):
            row = table.slice(i, 1).to_pylist()[0]
            yield {"file": fp, "row_idx": i, "row": row}
            if remaining is not None:
                remaining -= 1
                if remaining <= 0:
                    return


def encode_image(image_bytes: bytes, max_side: int = 1280, quality: int = 85) -> str:
    """Downscale an in-memory image and return a base64 JPEG data URL."""
    import base64

    buf = io.BytesIO()
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
        img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
