"""Single-file YAML configuration for all CoFE entry points.

Design
------

``configs/config.yaml`` is the only configuration file.  It holds a
shared ``paths`` section, a shared ``teacher`` section (endpoint and
credentials for the remote teacher API), and one section per entry
point (``prepare``, ``warmup``, ``finetune``, ``distill``,
``teacher_logprobs``, ``inference``).

Every entry point under ``scripts/`` accepts ``--config <yaml>`` plus
``--set key=value`` overrides, and reads its own section:

.. code-block:: python

    args = parse_with_config(parser, default_config="configs/config.yaml",
                             section="warmup")

Values may reference other entries through ``${paths.manifest}`` style
placeholders.  Precedence (lowest to highest)::

    built-in argparse defaults  <  section YAML  <  --set  <  CLI flags

``build_parser()`` functions keep their argparse definitions as the
schema; the YAML simply feeds ``parser.set_defaults`` so ``--help``
still documents every option.  No real filesystem paths or API
endpoints are hardcoded anywhere in the package.
"""

from __future__ import annotations

import argparse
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
DEFAULT_CONFIG = CONFIG_DIR / "config.yaml"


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


def _expand_str(s: str, table: Mapping[str, Any], depth: int) -> str:
    start = s.find("${")
    while start != -1:
        end = s.find("}", start)
        if end == -1:
            break
        ref = s[start + 2:end]
        val = _resolve(_lookup(table, ref), table, depth + 1)
        val_s = "" if val is None else str(val)
        if start == 0 and end == len(s) - 1:
            return val  # whole-string reference keeps the native type
        s = s[:start] + val_s + s[end + 1:]
        start = s.find("${", start + len(val_s))
    return s


def _resolve(obj: Any, table: Mapping[str, Any], depth: int = 0) -> Any:
    if depth > 8:
        raise ValueError("config placeholder nesting too deep (cycle?)")
    if isinstance(obj, str):
        return _expand_str(obj, table, depth)
    if isinstance(obj, dict):
        return {k: _resolve(v, table, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve(v, table, depth + 1) for v in obj]
    return obj


def load_config(path: str | Path | None = None) -> dict:
    """Load the config file and resolve internal ``${...}`` references."""
    raw = load_yaml(path or DEFAULT_CONFIG)
    return _resolve(raw, raw)


def get_section(path: str | Path | None, section: str) -> dict:
    """Return one section of the config file (interpolated, flat)."""
    cfg = load_config(path)
    data = cfg.get(section, {})
    if not isinstance(data, Mapping):
        raise ValueError(f"config section {section!r} must be a mapping")
    return dict(data)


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
    section: str | None = None,
) -> argparse.Namespace:
    """Parse ``argv`` with YAML-backed defaults from ``configs/config.yaml``.

    ``section`` selects which top-level mapping of the config file feeds
    ``parser.set_defaults`` (e.g. ``"warmup"``).  Order of application:
    parser defaults -> section YAML -> ``--set`` -> explicit CLI flags.
    Unknown YAML keys are ignored (they may target other entry points
    sharing the same file).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg_path, overrides = _extract_global_opts(argv)
    chosen = cfg_path or default_config

    if chosen is not None:
        cfg = get_section(chosen, section) if section else load_config(chosen)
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
        help="config YAML to load defaults from "
             f"(default: {DEFAULT_CONFIG.name})",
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
            + "\nSet them in configs/config.yaml, or pass them on the "
            "command line."
        )
