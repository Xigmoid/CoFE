<div align="center">

# CoFE

**Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models**

[![arXiv](https://img.shields.io/badge/arXiv-2612.08174-b31b1b.svg)](https://arxiv.org/abs/2612.08174)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f4e9c.svg)](https://aaai.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](#install)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Jiaxin Duan**<sup>1</sup> &nbsp;·&nbsp; **Shuai Zhao**<sup>1</sup> &nbsp;·&nbsp; **Dian Jiao**<sup>1</sup> &nbsp;·&nbsp; **Jiabing Leng**<sup>2,*</sup>

<sup>1</sup>China Electronics Cloud Technology Co., Ltd. &nbsp;&nbsp; <sup>2</sup>Peking University  
<sup>*</sup>Corresponding author

</div>

<p align="center">
  <img src="assets/figures/fig3_architecture.png" width="100%" alt="Architecture of CoFE">
</p>

<p align="center">
  <sub><b>Overview of CoFE.</b> DSE preserves the pretrained visual path on the native-resolution input and adds a thumbnail branch via a LoRA adaptor. DRFF treats the native view as a source of details missing from the thumbnail rather than as a second complete page representation.</sub>
</p>

> **CoFE** is an MLLM augmentation and fine-tuning framework built on *Coarse-plus-Fine differential-resolution encoding*: a page is read twice — a low-resolution **thumbnail** pass (40 DPI) supplies the coarse layout, while a native-resolution pass (100 DPI) is compressed by a learned **query extractor** into a small set of detail tokens ($N_q = 128$). Both streams are fused inside the vision tower, so the LLM sees a composite token space instead of pixel-hallucinated text.

<p align="center">
  <a href="#news">News</a> &nbsp;·&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#motivation">Motivation</a> &nbsp;·&nbsp;
  <a href="#repository-layout">Layout</a> &nbsp;·&nbsp;
  <a href="#install">Install</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#inference">Inference</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

---

## News

| Date | News |
|:----:|------|
| **Dec 2026** | CoFE is accepted to **AAAI 2027** (Main Technical Track). |
| **Dec 2026** | Paper released on [arXiv:2612.08174](https://arxiv.org/abs/2612.08174). |
| **Dec 2026** | Official code released in this repository. |

## Highlights

| | |
|:--|:--|
| **Dual-resolution visual encoding**<br>Resolution-conditioned LoRA branches the visual stream and encodes each page at both native (100 DPI) and thumbnail (40 DPI) resolution. | **Token-efficient detail**<br>Cascaded learnable-query resampling and thumbnail-gated masking compress the native stream into $N_q = 128$ detail tokens — **1,312 → 282 tokens per page (4.60×, −78.3%)** on Qwen3-VL-8B, with **97.1%** DocVQA accuracy retained. |
| **Strong VDU performance**<br>Improves the previous best by **0.7%–5.5%** across six VDU benchmarks and exceeds vanilla Qwen3-VL by **6.16** and **9.99** points on two long-text benchmarks. | **Long-document ready**<br>The compact composite representation supports long-document inference and RLVR post-training without context overflow. |

## Motivation

<p align="center">
  <img src="assets/figures/fig1_teaser.png" width="64%" alt="Resolution-context conflict">
</p>

<p align="center">
  <sub><b>Resolution-context conflict.</b> Native-resolution encoding outperforms non-native encoders (upper); higher-resolution input brings better accuracy at increased context cost (lower).</sub>
</p>

---

## Repository layout

```
.
├── assets/
│   └── figures/                    # paper figures used in this README
├── cofe/                           # shared library (importable package)
│   ├── config.py                   # YAML config system (paths + hyper-params)
│   ├── patching.py                 # install/restore the patched Qwen3-VL files
│   ├── common.py                   # datasets, collate, trainer, losses, freezing
│   ├── teacher_api.py              # OpenAI-compatible remote teacher + logprob cache
│   ├── docqa.py                    # parquet / image helpers for data prep
│   └── viz.py                      # low-res branch build + display helpers
├── configs/                        # ONE config file for everything
│   └── config.yaml                 # shared paths + teacher endpoint + per-stage sections
├── scripts/                        # thin CLI entry points (--config / --set)
│   ├── prepare_dataset.py          # build manifest.jsonl + page images
│   ├── warmup.py                   # Stage I (tiny --set max_steps=... = smoke test)
│   ├── finetune.py                 # Stage II (SFT + optional KL)
│   ├── distill.py                  # on-policy distillation (vLLM + remote teacher)
│   ├── build_teacher_logprobs.py   # offline teacher log-prob cache
│   └── run_inference.py            # greedy sampling sanity-check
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

**No real paths or API endpoints are hardcoded anywhere in the code.**
Everything lives in one YAML file:

1. Edit `configs/config.yaml` — model directories, dataset locations,
   the teacher endpoint, and the output root:

   ```yaml
   paths:
     student_model: /path/to/Qwen3-VL-Instruct
     manifest_dir: data/manifest
     manifest: ${paths.manifest_dir}/manifest.jsonl
     output_root: runs

   teacher:                      # remote teacher API (no endpoint in code)
     base_url: http://localhost:8000/v1
     api_key: null               # null -> TEACHER_API_KEY / OPENAI_API_KEY env
     model_name: <teacher-served-model-name>
   ```

2. Every entry point then runs with its config section, optionally overridden:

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

### Stage 0 · Data preparation

*Entry point:* `scripts/prepare_dataset.py` · *config section:* `prepare`

```bash
python scripts/prepare_dataset.py     # builds manifest.jsonl + page images
```

### Stage I · Warm-up

*Entry point:* `scripts/warmup.py` · *config section:* `warmup`

Freezes the LLM and the pre-trained vision blocks; trains the low-resolution
branch, the query extractor and the merger with LoRA on the vision blocks:

```bash
python scripts/warmup.py
# smoke run first (~30 min): same script, tiny budget
python scripts/warmup.py --set max_steps=100 --set n_samples=1000
```

`gate_warmup_steps` (default 500) anneals the fusion gate.

### Stage II · SFT + KL distillation

*Entry point:* `scripts/finetune.py` · *config section:* `finetune`

Full-parameter fine-tuning with an auxiliary KL term against a teacher served
over an OpenAI-compatible API:

```bash
python scripts/finetune.py                       # kl_weight: 0.0 -> pure SFT
python scripts/finetune.py --set kl_weight=0.5   # mix in the KL term
```

Use `--set disable_teacher=true` for plain SFT, and `teacher_cache_dir` to
reuse teacher log-probs across runs. `scripts/build_teacher_logprobs.py`
pre-computes an offline log-prob cache instead.

### On-policy distillation

*Entry point:* `scripts/distill.py` · *config section:* `distill`

The recommended recipe: the student is served by an in-process vLLM engine
for rollouts, and the teacher is queried through the API configured in the
shared `teacher` section. Each page is rendered twice
(`teacher_render_dpi: 100`, `student_render_dpi: 40`) and supports
reverse/top-k KL mixed with SFT:

```bash
python scripts/distill.py
python scripts/distill.py --set epochs=3      # extra overrides pass through
```

Runs on a single GPU (vLLM and training share it via
`vllm_student_mem_util`; tune to taste).

### Serving the teacher

Serve any OpenAI-compatible endpoint (e.g. vLLM) and point the shared
`teacher` section of `configs/config.yaml` at it:

```bash
vllm serve /path/to/teacher-checkpoint \
    --served-model-name <teacher-served-model-name> --port 8000
```

---

## Inference

```bash
python scripts/run_inference.py      # section: inference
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

If you find CoFE useful in your research, please cite our paper:

```bibtex
@inproceedings{duan2027cofe,
  title         = {CoFE: Advancing Visual Document Understanding with
                   Coarse-plus-Fine Encoding in Multimodal Large Language Models},
  author        = {Duan, Jiaxin and Zhao, Shuai and Jiao, Dian and Leng, Jiabing},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2612.08174},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.08174}
}
```

The arXiv version is available at [arXiv:2612.08174](https://arxiv.org/abs/2612.08174).
A machine-readable `CITATION.cff` is also provided at the repository root.

## License

Released under the [MIT License](LICENSE). The patched Qwen3-VL implementation in
`model/` derives from the Qwen team's code and remains subject to its original
Apache-2.0 terms; the base model weights carry their own license.

## Acknowledgements

Built on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and the Hugging Face
`transformers` ecosystem. Thanks to the AAAI 2027 reviewers for their feedback.
