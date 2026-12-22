
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _default_jsonl() -> Path | None:
    """Fall back to the distill_v4 run directory from configs/paths.yaml."""
    try:
        from cofe.config import load_paths
        return (
            Path(load_paths()["paths"]["output_root"]) / "distill_v4" / "train_log.jsonl"
        )
    except Exception:
        return None


DEFAULT_JSONL = _default_jsonl()
DEFAULT_OUT_DIR = DEFAULT_JSONL.parent / "figures" if DEFAULT_JSONL else None

DISPLAY_LABEL = {
    "kl":  "KL divergence",
    "nll": "NLL (Ground-Truth CE)",
}

def _read_jsonl(path: Path) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list[tuple[int, float]]] = {"kl": [], "nll": []}
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                print(
                    f"[plot_tb_logs] WARN: skipping {path}:{line_no} — "
                    f"bad JSON ({e})",
                    file=sys.stderr,
                )
                continue
            step = rec.get("step")
            if step is None:
                continue
            if rec.get("kl") is not None:
                out["kl"].append((int(step), float(rec["kl"])))
            if rec.get("nll") is not None:
                out["nll"].append((int(step), float(rec["nll"])))
    return {k: sorted(v, key=lambda kv: kv[0]) for k, v in out.items()}

def _ema(values, alpha: float = 0.1):
    if not values:
        return []
    out = [values[0]]
    s = values[0]
    for v in values[1:]:
        s = alpha * v + (1.0 - alpha) * s
        out.append(s)
    return out

def _plot_curves(series, out_path: Path, ema_alpha: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    palette = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    order = [k for k in ("kl", "nll") if series.get(k)]

    for idx, field in enumerate(order):
        items = series[field]
        if not items:
            continue
        steps, values = zip(*items)
        steps, values = list(steps), list(values)
        color = palette[idx % len(palette)]
        ax.plot(
            steps, values,
            color=color, linewidth=1.0, alpha=0.40,
        )
        sm = _ema(values, alpha=ema_alpha)
        ax.plot(
            steps, sm,
            label=f"{DISPLAY_LABEL[field]}",
            color=color, linewidth=2.2, alpha=0.95,
        )

    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(f"Distill Training Loss (EMA α={ema_alpha:.2f})")
    ax.legend(fontsize=9, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def _write_summary(series, out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "field", "n_points", "first", "last",
            "min", "step_at_min", "first_step", "last_step",
        ])
        for field, items in series.items():
            if not items:
                continue
            steps = [s for s, _ in items]
            values = [v for _, v in items]
            i = min(range(len(values)), key=lambda j: values[j])
            writer.writerow([
                field,
                len(values),
                f"{values[0]:.6f}",
                f"{values[-1]:.6f}",
                f"{values[i]:.6f}",
                steps[i],
                steps[0],
                steps[-1],
            ])

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    p.add_argument(
        "--jsonl", type=Path, default=DEFAULT_JSONL,
        help="Path to the train_log.jsonl file produced by the "
             "distillation entry points. Default: resolved from "
             "paths.output_root in configs/paths.yaml "
             "(<output_root>/distill_v4/train_log.jsonl).",
    )
    p.add_argument(
        "--out_dir", type=Path, default=DEFAULT_OUT_DIR,
        help="Directory to write the PNG + CSV summary. Default sits "
             "next to --jsonl.",
    )
    p.add_argument(
        "--ema_alpha", type=float, default=0.1,
        help="EMA smoothing factor (default 0.1).",
    )
    return p

def main() -> int:
    args = _build_argparser().parse_args()
    if args.jsonl is None:
        print(
            "[plot_tb_logs] no --jsonl given and configs/paths.yaml did not "
            "provide a default; pass --jsonl <train_log.jsonl>",
            file=sys.stderr,
        )
        return 1

    series = _read_jsonl(args.jsonl)
    series = {k: v for k, v in series.items() if v}
    if not series:
        print(
            f"[plot_tb_logs] no kl/nll records found in {args.jsonl}",
            file=sys.stderr,
        )
        return 1

    print(f"[plot_tb_logs] loaded series:")
    for field, items in series.items():
        print(f"  {field}: {len(items)} pts")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_png = args.out_dir / "jsonl_curves.png"
    out_csv = args.out_dir / "jsonl_curves_summary.csv"
    _plot_curves(series, out_png, ema_alpha=args.ema_alpha)
    _write_summary(series, out_csv)
    print(f"[plot_tb_logs] wrote {out_png}")
    print(f"[plot_tb_logs] wrote {out_csv}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
