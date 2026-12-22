"""YAML-driven configuration for all CoFE entry points.

Design
------
Every entry point under ``scripts/`` accepts ``--config <yaml>`` plus
``--set key=value`` overrides.  Two layers of YAML are combined:

1. ``configs/paths.yaml`` -- the *only* place where machine-specific
   locations (model directories, datasets, output roots) live.  It is
   meant to be edited by the user (or overridden per run).
2. ``configs/<stage>.yaml`` -- per-stage defaults.  Values may reference
   the paths file through ``${paths.models.student}`` style placeholders.

Precedence (lowest to highest)::

    built-in argparse defaults  <  stage YAML  <  --set overrides  <  CLI flags

``build_parser()`` functions keep their argparse definitions as the
single schema description; the YAML simply feeds ``parser.set_defaults``
so that ``--help`` still documents every option.

No real filesystem paths are hardcoded anywhere in the package: run
``python scripts/<entry>.py --help`` after editing ``configs/paths.yaml``
and everything resolves from there.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import yaml
except ImportError as _e:  # pragma: no cover
    raise ImportError(
        "PyYAML is required for CoFE configuration files. "
        "Install it with: pip install pyyaml"
    ) from _e

# --------------------------------------------------------------------------
# Locations
# --------------------------------------------------------------------------

def repo_root() -> Path:
    """Repository root (the directory that contains ``cofe/``)."""
    return Path(__file__).resolve().parent.parent


CONFIG_DIR = repo_root() / "configs"
PATHS_CONFIG = CONFIG_DIR / "paths.yaml"


# --------------------------------------------------------------------------
# Loading and interpolation
# --------------------------------------------------------------------------

def load_yaml(path: str | Path) -> dict:
    """Load a YAML file, returning ``{}`` for an empty file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def _lookup(table: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = table
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            raise KeyError(f"unresolved config reference '${{{dotted}}}'")
        cur = cur[part]
    return cur


def interpolate(obj: Any, table: Mapping[str, Any], _depth: int = 0) -> Any:
    """Recursively expand ``${a.b.c}`` placeholders against ``table``.

    Placeholders may be embedded in strings (e.g.
    ``${paths.output_root}/stage1``).  Up to 8 levels of chained
    references are followed so paths.yaml entries can reference each
    other.
    """
    if _depth > 8:
        raise ValueError("config placeholder nesting too deep (cycle?)")
    if isinstance(obj, str):
        out = obj
        for _ in range(8):
            if not isinstance(out, str) or "${" not in out:
                break
            new = _expand_str(out, table, _depth)
            if new == out:
                break
            out = new
        return out if isinstance(out, str) else out
    if isinstance(obj, dict):
        return {k: interpolate(v, table, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [interpolate(v, table, _depth + 1) for v in obj]
    return obj


def _expand_str(s: str, table: Mapping[str, Any], depth: int) -> str:
    start = s.find("${")
    while start != -1:
        end = s.find("}", start)
        if end == -1:
            break
        ref = s[start + 2:end]
        val = interpolate(_lookup(table, ref), table, depth + 1)
        val_s = "" if val is None else str(val)
        if start == 0 and end == len(s) - 1:
            return val  # whole-string reference keeps the native type
        s = s[:start] + val_s + s[end + 1:]
        start = s.find("${", start + len(val_s))
    return s


def _coerce(s: str) -> Any:
    """Best-effort scalar coercion for values assembled from fragments."""
    if not isinstance(s, str):
        return s
    low = s.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def load_paths(paths_file: str | Path | None = None) -> dict:
    """Load ``paths.yaml`` and resolve internal ``${paths.*}`` references."""
    raw = load_yaml(paths_file or PATHS_CONFIG)
    return interpolate(raw, raw)


def load_stage_config(
    stage_file: str | Path,
    paths_file: str | Path | None = None,
) -> dict:
    """Load a stage config, resolving ``${...}`` against ``paths.yaml``.

    A flat mapping is expected; nested sections are flattened with ``__``
    separators so they can still target argparse dests like
    ``teacher.base_url`` (useful for grouping).
    """
    paths = load_paths(paths_file)
    table: dict[str, Any] = {"paths": paths.get("paths", paths)}
    raw = load_yaml(stage_file)
    flat: dict[str, Any] = {}

    def _flatten(prefix: str, obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, Mapping):
                    _flatten(key, v)
                else:
                    flat[key] = v

    _flatten("", raw)
    flat = interpolate(flat, table)
    # nested section keys ("a.b") become argparse dests with underscores
    return {k.replace(".", "__"): v for k, v in flat.items()}


# --------------------------------------------------------------------------
# argparse integration
# --------------------------------------------------------------------------

def _extract_global_opts(argv: Sequence[str]) -> tuple[str | None, list[tuple[str, str]]]:
    """Pull ``--config`` / ``--set`` out of argv without a full parse."""
    cfg: str | None = None
    overrides: list[tuple[str, str]] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--config":
            cfg = argv[i + 1]
            i += 2
        elif tok.startswith("--config="):
            cfg = tok.split("=", 1)[1]
            i += 1
        elif tok == "--set":
            overrides.append(_split_override(argv[i + 1]))
            i += 2
        elif tok.startswith("--set="):
            overrides.append(_split_override(tok.split("=", 1)[1]))
            i += 1
        else:
            i += 1
    return cfg, overrides


def _split_override(expr: str) -> tuple[str, str]:
    if "=" not in expr:
        raise ValueError(f"--set expects key=value, got {expr!r}")
    key, val = expr.split("=", 1)
    return key.strip(), val


def _coerce_override(val: str) -> Any:
    """Parse ``--set`` values as YAML scalars (ints, floats, bools, null)."""
    return yaml.safe_load(val)


def _parser_dests(parser: argparse.ArgumentParser) -> set[str]:
    return {a.dest for a in parser._actions}  # noqa: SLF001


def parse_with_config(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    default_config: str | Path | None = None,
) -> argparse.Namespace:
    """Parse ``argv`` with YAML-backed defaults.

    Order of application: parser defaults -> stage YAML -> ``--set`` ->
    explicit CLI flags.  Unknown top-level YAML keys are ignored (they
    may target other entry points sharing the same file).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg_path, overrides = _extract_global_opts(argv)
    chosen = cfg_path or default_config

    if chosen is not None:
        cfg = load_stage_config(chosen)
        known = _parser_dests(parser)
        parser.set_defaults(**{k: v for k, v in cfg.items() if k in known})

    args = parser.parse_args(argv)

    for key, raw in overrides:
        val = _coerce_override(raw)
        if hasattr(args, key):
            setattr(args, key, val)
        elif "." in key or "__" in key:
            raise SystemExit(
                f"--set {key}={raw}: unknown option for this entry point "
                f"(see --help)"
            )
        else:
            setattr(args, key, val)  # allow custom/user keys
    return args


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Register ``--config`` / ``--set`` on a parser (for --help visibility)."""
    group = parser.add_argument_group("configuration")
    group.add_argument(
        "--config", default=None, metavar="YAML",
        help=f"stage YAML to load defaults from (default: see script; "
             f"paths resolved via {PATHS_CONFIG.name})",
    )
    group.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override a single config value, repeatable",
    )


def require_paths(args: argparse.Namespace, fields: Iterable[str]) -> None:
    """Raise a helpful error when mandatory path options are unset."""
    missing = [f for f in fields if not getattr(args, f, None)]
    if missing:
        raise SystemExit(
            "missing required path option(s): "
            + ", ".join(f"--{f.replace('_', '-')}" for f in missing)
            + "\nSet them in configs/paths.yaml + your stage config, "
            "or pass them on the command line."
        )
