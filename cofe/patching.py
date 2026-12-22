"""Install / restore the patched Qwen3-VL files inside ``transformers``.

CoFE extends the Qwen3-VL vision tower (dual-branch encoding + query
extractor).  The patched implementation lives in ``model/`` at the
repository root and must shadow the upstream
``transformers/models/qwen3_vl/*.py`` files at import time.

Importing :func:`install_user_files` and calling it at the very top of an
entry point (BEFORE importing ``transformers``) will:

1. apply small compatibility shims so the patched files also run on
   ``transformers`` releases that predate ``transformers.vision_utils``;
2. back up the installed upstream files once into a per-environment
   backup directory under the repository root (idempotent);
3. copy the patched files over the installed copies;
4. invalidate ``importlib`` caches so the next ``transformers`` import
   re-reads the swapped files.

:func:`restore_upstream` undoes the swap (also available implicitly via
the helpers used by the entry points).
"""

from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import site
import sys
import sysconfig
import types
from pathlib import Path

from cofe.config import repo_root

PROJECT_ROOT = repo_root()
MODEL_DIR = PROJECT_ROOT / "model"

FILES = (
    "modeling_qwen3_vl.py",
    "processing_qwen3_vl.py",
    "configuration_qwen3_vl.py",
)

# The dual-branch modeling file is shipped under a versioned name; it is
# what gets installed as ``modeling_qwen3_vl.py``.
MODELING_SOURCE = "modeling_qwen3_vl_v2.py"


# ---------------------------------------------------------------------------
# Compatibility shims
# ---------------------------------------------------------------------------
def _identity_kernel_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]

    def wrap(fn):
        return fn

    return wrap


def _install_initialization_stub() -> None:
    if "transformers.initialization" in sys.modules:
        return
    import importlib.util
    if importlib.util.find_spec("transformers.initialization") is not None:
        return

    import torch  # local import: torch must already be importable
    stub = types.ModuleType("transformers.initialization")
    stub.copy_ = lambda tensor, source: tensor.data.copy_(source)
    stub.normal_ = torch.nn.init.normal_
    sys.modules["transformers.initialization"] = stub


def _install_integrations_shim() -> None:
    try:
        import transformers.integrations as tints  # noqa: F401
    except ImportError:
        return

    missing = [
        "use_kernel_forward_from_hub",
        "use_kernel_func_from_hub",
        "use_kernelized_func",
    ]
    for name in missing:
        if not hasattr(tints, name):
            setattr(tints, name, _identity_kernel_decorator)
            if hasattr(tints, "__all__") and isinstance(tints.__all__, (list, tuple)):
                if name not in tints.__all__:
                    tints.__all__ = list(tints.__all__) + [name]


def _install_accepts_precomputed_kwargs_shim() -> None:
    """Add ``accepts_precomputed_kwargs`` to ``transformers.utils.generic``
    if it's missing (transformers < 5.10)."""
    try:
        from transformers.utils import generic as _generic  # noqa: F401
    except ImportError:
        return
    if hasattr(_generic, "accepts_precomputed_kwargs"):
        return

    import inspect
    from functools import wraps

    _KNOWN_MODALITIES = ("image", "video", "audio")

    def accepts_precomputed_kwargs(modality: str):
        """Backport of ``transformers.utils.generic.accepts_precomputed_kwargs``
        from transformers 5.10+. Strips ``<modality>_`` prefix from incoming
        kwargs whose stripped name isn't an existing parameter, and drops
        kwargs prefixed with another known modality."""
        prefix = f"{modality}_"
        other_prefixes = tuple(f"{m}_" for m in _KNOWN_MODALITIES if m != modality)

        def decorator(func):
            existing_params = set(inspect.signature(func).parameters)

            @wraps(func)
            def wrapper(*args, **kwargs):
                translated = {}
                for k, v in kwargs.items():
                    if k.startswith(other_prefixes):
                        continue
                    if k.startswith(prefix) and k not in existing_params:
                        translated[k.removeprefix(prefix)] = v
                    else:
                        translated[k] = v
                return func(*args, **translated)

            return wrapper

        return decorator

    _generic.accepts_precomputed_kwargs = accepts_precomputed_kwargs
    if hasattr(_generic, "__all__") and isinstance(_generic.__all__, (list, tuple)):
        if "accepts_precomputed_kwargs" not in _generic.__all__:
            _generic.__all__ = list(_generic.__all__) + ["accepts_precomputed_kwargs"]


def _install_vision_utils_shim() -> None:
    """Provide ``transformers.vision_utils`` helpers used by the patched
    modeling file (see module docstring in the upstream project)."""
    import torch
    import torch.nn.functional as F

    def _patched_get_vision_bilinear_indices_and_weights(
        grid_thw, num_grid_per_side, spatial_merge_size, kwargs=None
    ):
        if kwargs is not None:
            bilinear_indices = kwargs.pop("bilinear_indices", None)
            bilinear_weights = kwargs.pop("bilinear_weights", None)
            if bilinear_indices is not None and bilinear_weights is not None:
                return bilinear_indices, bilinear_weights
        side = num_grid_per_side
        merge_size = spatial_merge_size
        device = grid_thw.device

        idx_parts = [[] for _ in range(4)]
        weight_parts = [[] for _ in range(4)]

        def _round_up(x, m):
            return ((x + m - 1) // m) * m

        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            h_pad = _round_up(h, merge_size)
            w_pad = _round_up(w, merge_size)

            h_grid = torch.linspace(0, side - 1, h_pad, device=device)
            w_grid = torch.linspace(0, side - 1, w_pad, device=device)
            h_floor = h_grid.int()
            w_floor = w_grid.int()
            h_ceil = (h_floor + 1).clamp(max=side - 1)
            w_ceil = (w_floor + 1).clamp(max=side - 1)
            h_frac = h_grid - h_floor
            w_frac = w_grid - w_floor

            h_floor_offset = h_floor * side
            h_ceil_offset = h_ceil * side

            corner_indices = [
                (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
                (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
            ]
            corner_weights = [
                ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
                ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
                (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
                (h_frac[:, None] * w_frac[None, :]).flatten(),
            ]

            h_idx = torch.arange(h_pad, device=device).view(h_pad // merge_size, merge_size)
            w_idx = torch.arange(w_pad, device=device).view(w_pad // merge_size, merge_size)
            reorder = (
                (h_idx[:, :, None, None] * w_pad + w_idx[None, None, :, :])
                .transpose(1, 2)
                .flatten()
            )
            reorder_real = reorder[reorder < h * w]

            for k in range(4):
                idx_parts[k].append(corner_indices[k][reorder_real].repeat(t))
                weight_parts[k].append(corner_weights[k][reorder_real].repeat(t))

        bilinear_indices = torch.stack([torch.cat(p) for p in idx_parts], dim=0)
        bilinear_weights = torch.stack([torch.cat(p) for p in weight_parts], dim=0)
        return bilinear_indices, bilinear_weights

    def _patched_get_vision_position_ids(grid_thw, spatial_merge_size, kwargs=None):
        """Tolerates image grids where h/w are not multiples of
        ``merge_size`` (the low-res branch uses ``merge_size=4``)."""
        if kwargs is not None and (position_ids := kwargs.pop("position_ids", None)) is not None:
            return position_ids
        device = grid_thw.device
        if isinstance(spatial_merge_size, int):
            spatial_merge_size = torch.tensor(
                [spatial_merge_size], device=device
            ).expand(len(grid_thw))

        all_position_ids = []
        for (t, h, w), ms in zip(grid_thw.tolist(), spatial_merge_size.tolist()):
            t, h, w, ms = int(t), int(h), int(w), int(ms)
            nb_r = (h + ms - 1) // ms
            nb_c = (w + ms - 1) // ms

            b_r_g, b_c_g, i_r_g, i_c_g = torch.meshgrid(
                torch.arange(nb_r, device=device),
                torch.arange(nb_c, device=device),
                torch.arange(ms, device=device),
                torch.arange(ms, device=device),
                indexing="ij",
            )
            i_pos = b_r_g * ms + i_r_g
            j_pos = b_c_g * ms + i_c_g
            valid = (i_pos < h) & (j_pos < w)
            rows = i_pos[valid]
            cols = j_pos[valid]
            all_position_ids.append(torch.stack([rows, cols], dim=-1).repeat(t, 1))
        return torch.cat(all_position_ids, dim=0)

    def _fallback_get_vision_cu_seqlens(grid_thw, kwargs=None):
        if kwargs is not None and (cu_seqlens := kwargs.pop("cu_seqlens", None)) is not None:
            return cu_seqlens
        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        return F.pad(cu_seqlens, (1, 0), value=0)

    existing = sys.modules.get("transformers.vision_utils")
    if existing is None:
        import importlib.util
        spec_exists = importlib.util.find_spec("transformers.vision_utils") is not None
        if not spec_exists:
            module = types.ModuleType("transformers.vision_utils")
            module.__doc__ = (
                "Vision utility helpers backported from newer transformers "
                "releases so the patched Qwen3-VL modeling file can import "
                "them on older versions."
            )
            module.get_vision_cu_seqlens = _fallback_get_vision_cu_seqlens
            module.get_vision_position_ids = _patched_get_vision_position_ids
            module.get_vision_bilinear_indices_and_weights = (
                _patched_get_vision_bilinear_indices_and_weights
            )
            sys.modules["transformers.vision_utils"] = module
            return

    # Module exists: monkey-patch so the low-res branch works even when
    # the image grid isn't a multiple of merge_size.
    try:
        from transformers.vision_utils import (
            get_vision_bilinear_indices_and_weights as _upstream_bilin,
            get_vision_position_ids as _upstream_pos,
        )
    except Exception:
        return
    existing = sys.modules["transformers.vision_utils"]
    if not getattr(_upstream_bilin, "_cofe_patched", False):
        _patched_get_vision_bilinear_indices_and_weights._cofe_patched = True
        setattr(
            existing,
            "get_vision_bilinear_indices_and_weights",
            _patched_get_vision_bilinear_indices_and_weights,
        )
    if not getattr(_upstream_pos, "_cofe_patched", False):
        _patched_get_vision_position_ids._cofe_patched = True
        setattr(existing, "get_vision_position_ids", _patched_get_vision_position_ids)


# ---------------------------------------------------------------------------
# Locate the installed transformers qwen3_vl directory
# ---------------------------------------------------------------------------
def _find_qwen3vl_dir() -> Path:
    override = os.environ.get("COFE_HF_QWEN3VL_DIR")
    if override:
        p = Path(override)
        if p.is_dir():
            return p
        raise RuntimeError(
            f"COFE_HF_QWEN3VL_DIR={override} does not exist or is not a dir."
        )

    try:
        import transformers  # noqa: F401
        candidate = (
            Path(transformers.__file__).resolve().parent / "models" / "qwen3_vl"
        )
        if candidate.is_dir():
            return candidate
    except ImportError:
        pass

    candidates = list(site.getsitepackages() or [])
    try:
        candidates.append(sysconfig.get_paths().get("purelib", ""))
    except Exception:
        pass

    for sp in candidates:
        try:
            candidate = Path(sp) / "transformers" / "models" / "qwen3_vl"
        except Exception:
            continue
        if candidate.is_dir():
            return candidate

    raise RuntimeError(
        "Could not locate `transformers/models/qwen3_vl` in this environment.\n"
        f"  site-packages searched: {candidates}\n"
        "  Set COFE_HF_QWEN3VL_DIR to the correct path."
    )


def backup_dir_for(target: Path) -> Path:
    """Per-environment backup directory (stable across runs)."""
    return PROJECT_ROOT / (
        f".hf_qwen3vl_backup_{hashlib.md5(str(target).encode()).hexdigest()[:8]}"
    )


# ---------------------------------------------------------------------------
# Swap logic
# ---------------------------------------------------------------------------
def install_user_files(verbose: bool = True) -> Path:
    """Copy the patched Qwen3-VL files into the installed transformers
    package. Returns the target directory."""
    _install_initialization_stub()
    _install_integrations_shim()
    _install_accepts_precomputed_kwargs_shim()
    _install_vision_utils_shim()

    target = _find_qwen3vl_dir()
    backup_dir = backup_dir_for(target)
    backup_dir.mkdir(exist_ok=True)

    sources = {
        "modeling_qwen3_vl.py": MODEL_DIR / MODELING_SOURCE,
        "processing_qwen3_vl.py": MODEL_DIR / "processing_qwen3_vl.py",
        "configuration_qwen3_vl.py": MODEL_DIR / "configuration_qwen3_vl.py",
    }
    for fname, src_user in sources.items():
        if not src_user.exists():
            raise FileNotFoundError(f"patched file missing: {src_user}")
        backup_path = backup_dir / fname
        if not backup_path.exists():
            shutil.copy2(target / fname, backup_path)
        shutil.copy2(src_user, target / fname)

    # example configs (config.json / preprocessor_config.json) are NOT
    # installed into transformers -- they belong to checkpoints.

    pycache = target / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)

    importlib.invalidate_caches()

    for mod_name in (
        "transformers.models.qwen3_vl.modeling_qwen3_vl",
        "transformers.models.qwen3_vl.processing_qwen3_vl",
        "transformers.models.qwen3_vl.configuration_qwen3_vl",
    ):
        sys.modules.pop(mod_name, None)

    if verbose:
        print(f"[cofe] installed patched qwen3_vl files into {target}")
        print(f"[cofe] backup dir          = {backup_dir}")
    return target


def restore_upstream(target: Path | None = None, verbose: bool = True) -> None:
    """Restore the upstream transformers files from the backup directory.

    No-op when ``COFE_KEEP_PATCHED=1`` is set (useful to inspect state
    after a crashed run).
    """
    if os.environ.get("COFE_KEEP_PATCHED") == "1":
        return
    try:
        target = target or _find_qwen3vl_dir()
    except RuntimeError:
        return
    backup_dir = backup_dir_for(target)
    if not backup_dir.exists():
        return
    for fname in FILES:
        backup = backup_dir / fname
        if backup.exists():
            shutil.copy2(backup, target / fname)
    pycache = target / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)
    importlib.invalidate_caches()
    for mod_name in (
        "transformers.models.qwen3_vl.modeling_qwen3_vl",
        "transformers.models.qwen3_vl.processing_qwen3_vl",
        "transformers.models.qwen3_vl.configuration_qwen3_vl",
    ):
        sys.modules.pop(mod_name, None)
    if verbose:
        print(f"[cofe] restored upstream qwen3_vl files in {target}")
