"""CoFE: Coarse-plus-Fine Encoding for Visual Document Understanding.

A lightweight library shared by all CoFE entry points:

- :mod:`cofe.config`    -- YAML-driven configuration (paths, models, hyper-params)
- :mod:`cofe.patching`  -- install/restore the patched Qwen3-VL files
- :mod:`cofe.common`    -- datasets, collate, trainer, losses, freezing helpers
- :mod:`cofe.teacher_api` -- OpenAI-compatible remote teacher client + cache
- :mod:`cofe.docqa`     -- parquet / image helpers for dataset preparation
- :mod:`cofe.viz`       -- low-res branch helpers and diff visualisation
"""

__version__ = "0.2.0"
