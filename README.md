# CoFE: Coarse-plus-Fine Encoding for Visual Document Understanding

Official code release for the paper:

> **CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models**
> Accepted to **AAAI 2027**.

CoFE is an MLLM augmentation and fine-tuning framework built on *Coarse-plus-Fine
differential-resolution encoding*. A page is read twice: a low-resolution
"thumbnail" pass (40 DPI) supplies the coarse layout, while a native-resolution
pass (100 DPI) is compressed by a learned **query extractor** into a small set of
detail tokens ($N_q = 128$). Both streams are fused inside the vision tower, so the
LLM sees a composite token space instead of pixel-hallucinated text. On the
Qwen3-VL-8B backbone this cuts the visual budget from **1,312 to 282 tokens per page
(4.60x, -78.3%)** with a 97.1% retention of DocVQA accuracy, and unlocks
long-document and RL post-training that overflow the original context.

---

## Repository layout

```
.
├── cofe/                           # shared library (importable package)
│   ├── config.py                   # YAML config system (paths + hyper-params)
│   ├── patching.py                 # install/restore the patched Qwen3-VL files
│   ├── common.py                   # datasets, collate, trainer, losses, freezing
│   ├── teacher_api.py              # OpenAI-compatible remote teacher + logprob cache
│   ├── docqa.py                    # parquet / image helpers for data prep
│   └── viz.py                      # low-res branch build + display helpers
├── configs/                        # ALL paths & hyper-parameters live here
│   ├── paths.yaml                  # <- the only file with machine-specific paths
│   ├── prepare_dataset.yaml
│   ├── warmup.yaml                 # Stage I
│   ├── mini_warmup.yaml            # Stage I smoke test
│   ├── finetuning.yaml             # Stage II (SFT + optional KL)
│   ├── distill_v4.yaml             # on-policy distillation (recommended)
│   ├── distill_local.yaml          # two-GPU local-teacher variant
│   ├── teacher_logprobs.yaml       # offline teacher log-prob cache
│   └── inference.yaml
├── scripts/                        # thin CLI entry points (--config / --set)
│   ├── prepare_dataset.py
│   ├── warmup.py / mini_warmup.py
│   ├── finetune.py
│   ├── distill_v4.py / distill_local.py
│   ├── build_teacher_logprobs.py
│   ├── run_inference.py
│   ├── run_distill_v4.sh           # multi-GPU launcher (GPU discovery + torchrun)
│   ├── run_distill_local.sh        # local-teacher variant launcher
│   └── serve_teacher.sh            # vLLM teacher endpoint
├── tools/                          # developer diagnostics (not part of the pipeline)
│   ├── diag_image_loading.py       # probe manifest → processor → pixel_values
│   ├── mini_test.py                # quick processor sanity check
│   └── plot_tb_logs.py             # plot KL / NLL curves from train_log.jsonl
├── model/                          # patched Qwen3-VL implementation (the CoFE model)
│   ├── modeling_qwen3_vl_v2.py     # dual-branch vision tower + query extractor
│   ├── processing_qwen3_vl.py      # dual-resolution image processor
│   ├── configuration_qwen3_vl.py   # use_dual_branch, num_query_tokens=128, ...
│   ├── config.json                 # example model config
│   └── preprocessor_config.json    # token_budget=1280, low_res_downsample_ratio=0.5
├── docs/
│   ├── ALGORITHM_DESIGN.md         # architecture deep-dive (dual branch, fusion)
│   ├── TRAINING_GUIDE.md           # two-stage recipe with tested hyper-parameters
│   ├── CONFIG.md                   # how the YAML configuration system works
│   └── DATA.md                     # data formats + manifest preparation
└── tests/
    └── test_config.py              # config system unit tests
```

### Model side at a glance

`model/config.json` enables the dual branch:

```json
"vision_config": {
  "use_dual_branch": true,
  "num_query_tokens": 128,
  "low_res_spatial_merge_size": 2
}
```

`model/preprocessor_config.json` controls the coarse stream:

```json
{ "token_budget": 1280, "low_res_downsample_ratio": 0.5 }
```

The patched files are installed over the `transformers` Qwen3-VL implementation
at runtime by `cofe/patching.py` (originals are backed up; `restore_upstream()`
undoes the swap), so a matching `transformers` build is required — see
[Install](#install).

---

## Install

```bash
git clone https://github.com/Xigmoid/CoFE.git
cd CoFE

conda create -n cofe python=3.11 -y
conda activate cofe
pip install -r requirements.txt
pip install -e .          # makes `import cofe` available everywhere
python -m pytest tests/ -q   # sanity-check the config system
```

`transformers` must ship `models/qwen3_vl` (tested with `4.57.0.dev0`;
`cofe/patching.py` carries compatibility shims for somewhat older releases).
FlashAttention-2 is optional but recommended (`attn_impl: flash_attention_2`).

---

## Configuration

**No real paths are hardcoded anywhere in the code.** Everything lives in YAML:

1. Edit `configs/paths.yaml` — model directories, dataset locations, the
   teacher endpoint, and the output root:

   ```yaml
   paths:
     models:
       student: /path/to/Qwen3-VL-8B-Instruct
       teacher: /path/to/Qwen3-VL-30B-Instruct
     data:
       manifest_dir: data/manifest
       raw_dirs: [/path/to/DocVQA/train, /path/to/InfographicVQA/train]
     teacher_api:
       base_url: http://localhost:8000/v1
       model_name: <teacher-served-model-name>
     output_root: runs
   ```

2. Every entry point then runs with its stage config, optionally overridden:

   ```bash
   python scripts/warmup.py                          # pure config
   python scripts/warmup.py --set max_steps=1000     # per-run tweak
   python scripts/warmup.py --config my.yaml         # alternative file
   python scripts/warmup.py --max_steps 1000         # CLI flags still win
   ```

See [docs/CONFIG.md](docs/CONFIG.md) for the full precedence rules, and
[docs/DATA.md](docs/DATA.md) for the data formats.

---

## Training

### Stage 0 — data (`scripts/prepare_dataset.py`)

```bash
python scripts/prepare_dataset.py     # builds manifest.jsonl + page images
```

### Stage I — warm-up (`scripts/warmup.py`, config: `configs/warmup.yaml`)

Freezes the LLM and the pre-trained vision blocks; trains the low-resolution
branch, the query extractor and the merger with LoRA on the vision blocks:

```bash
python scripts/warmup.py
# smoke test first (~30 min):
python scripts/mini_warmup.py
```

`gate_warmup_steps` (default 500) anneals the fusion gate.

### Stage II — SFT + KL distillation (`scripts/finetune.py`, config: `configs/finetuning.yaml`)

Full-parameter fine-tuning with an auxiliary KL term against a teacher served
over an OpenAI-compatible API:

```bash
python scripts/finetune.py                       # kl_weight: 0.0 -> pure SFT
python scripts/finetune.py --set kl_weight=0.5   # mix in the KL term
```

Use `--set disable_teacher=true` for plain SFT, and `teacher_cache_dir` to
reuse teacher log-probs across runs. `scripts/build_teacher_logprobs.py`
pre-computes an offline log-prob cache instead.

### On-policy distillation (`scripts/distill_v4.py`, config: `configs/distill_v4.yaml`)

The recommended recipe: the student is served by vLLM on GPU 0 for rollouts,
the trainer owns the remaining GPUs, and the teacher is queried through the
API. Each page is rendered twice (`teacher_render_dpi: 100`,
`student_render_dpi: 40`) and supports reverse/top-k KL mixed with SFT:

```bash
bash scripts/run_distill_v4.sh                     # GPU discovery + torchrun
bash scripts/run_distill_v4.sh --set epochs=3      # extra overrides pass through
```

Requires **≥ 2 visible GPUs** (GPU 0 for vLLM, the rest for DDP training).
`scripts/distill_local.py` is the older variant that keeps teacher and student
on local GPUs:

```bash
bash scripts/run_distill_local.sh --set distributed=true --set student_gpus=0,1
```

### Serving the teacher

```bash
bash scripts/serve_teacher.sh        # reads paths.models.teacher + paths.teacher_api
```

---

## Inference

```bash
python scripts/run_inference.py      # uses configs/inference.yaml
```

Loads the checkpoint with the dual branch enabled and writes sampled
predictions for scoring with your benchmark harness of choice.

---

## Tests

```bash
python -m pytest tests/ -q
```

---

## Citation

```bibtex
@inproceedings{cofe2027,
  title     = {CoFE: Advancing Visual Document Understanding with
               Coarse-plus-Fine Encoding in Multimodal Large Language Models},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

The author list and page numbers will be filled in once the camera-ready metadata
is public.

## License

Released under the [MIT License](LICENSE). The patched Qwen3-VL implementation in
`model/` derives from the Qwen team's code and remains subject to its original
Apache-2.0 terms; the base model weights carry their own license.

## Acknowledgements

Built on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and the Hugging Face
`transformers` ecosystem. Thanks to the AAAI 2027 reviewers for their feedback.
