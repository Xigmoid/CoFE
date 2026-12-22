# Training guide for the dual-branch Qwen3-VL

This guide is the canonical reference for training the dual-branch Qwen3-VL
in this repository. The two scripts under this directory implement the two
recommended stages; the hyperparameters below are the **starting point**
that the author has tested and that are known to converge. Tweak as
needed, but log the changes against the metrics in §3.

## 0. Quick start

```bash
# Stage 1: warm up the new modules (LoRA on ViT + new modules full-rank)
python -m train.warmup \
    --model_path /path/to/Qwen3-VL-4B-Instruct \
    --data_path data/warmup.jsonl \
    --output_dir ./ckpt/warmup \
    --epochs 1 --batch_size 1 --grad_accum 8 --lr 1e-4 \
    --gradient_checkpointing

# Stage 2: full SFT with KL distillation
python -m train.finetuning \
    --model_path /path/to/Qwen3-VL-4B-Instruct \
    --warmup_ckpt ./ckpt/warmup/final \
    --data_path data/sft.jsonl \
    --output_dir ./ckpt/finetune \
    --epochs 1 --batch_size 1 --grad_accum 8 \
    --lr 1e-5 --lm_lr 5e-6 \
    --kl_weight 0.5 \
    --gradient_checkpointing
```

> **Important**: both scripts expect the user-modified files in
> `model/` to have been injected into the installed `transformers`
> package. The simplest way to guarantee this is to run
> `python scripts/warmup.py --set max_steps=100` once before training (its `install_user_files()` does the
> injection and the `atexit` hook will restore the originals on exit —
> however the training processes themselves don't restore, so they will
> leave the injection in place; run `_restore_files()` manually if you
> need to).

---

## 1. Stage 1 — Warmup

**Goal**: align the new modules (`query_extractor`, `low_res_merger`)
with the LLM, while keeping the pretrained ViT knowledge largely intact.

### 1.1 What is trainable

| Module | State | Update mechanism |
|---|---|---|
| `model.model.visual.blocks.*` (ViT) | Frozen, but wrapped in a LoRA adapter | Low-rank ΔW on `attn.in_proj_weight` and `attn.out_proj.weight` |
| `model.model.visual.merger` (high-res merger) | Frozen | (LoRA not applied; this merger is not used in dual-branch) |
| `model.model.visual.low_res_merger` | **Full rank** (random init) | Standard AdamW |
| `model.model.visual.query_extractor` | **Full rank** (random init) | Standard AdamW |
| `model.model.language_model.*` | Frozen | — |
| `lm_head` | Frozen | — |

### 1.2 Hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| LoRA rank | 16 | Range 8-32; below 8 is too restrictive |
| LoRA α | 32 (= 2×rank) | Standard scaling |
| LoRA dropout | 0.05 | Anti-noise |
| LoRA target | `attn.in_proj_weight`, `attn.out_proj.weight` | Don't touch MLP |
| LR (LoRA + new modules) | 1e-4 | AdamW, β=(0.9, 0.999) |
| Weight decay | 0.01 | |
| Warmup ratio | 0.05 | |
| LR schedule | cosine | |
| Per-device batch size | 1 | |
| Gradient accumulation | 8 | Effective batch = 8 |
| Max gradient norm | 1.0 | Always set |
| Gradient checkpointing | on | Saves ~30% memory |
| Epochs | 1 | ~1000-3000 steps is usually enough |
| Max length | 4096 | Cap text+vision tokens |
| bf16 | on | Only on Ampere+ GPUs; otherwise use fp16 or disable |
| Gate-warmup steps | 500 | Disable `gate_balance` loss for the first 500 steps so the gate can drift up from its init ≈0.12 |

### 1.3 Loss

```text
total = lm_loss
      + 0.01  * diversity_loss            # anti-collapse: cos²(hi, lo) → 0
      + 0.001 * gate_balance_loss         # anti-saturation: gate.mean → 0.5
                                          # (skipped for the first 500 steps)
      + 0.001 * novelty_loss              # anti-vanishing: ||novelty|| → ~8
```

`lm_loss` is the standard next-token CE on the answer portion of the
sequence. The auxiliary losses are computed inside `DualBranchTrainer`
from the intermediates stashed in
`model.model.visual._last_query_extractor_output`.

### 1.4 Save format

`warmup.py` saves:

* `<output_dir>/final/` — full HF model checkpoint (LoRA already merged
  into the base weights).
* `<output_dir>/final/lora_adapter/` — the small LoRA adapter only
  (handy if you want to ship just the adapter to someone using the
  original Qwen3-VL).
* `warmup_args.json` — the CLI args for reproducibility.

---

## 2. Stage 2 — Finetuning (full-parameter SFT + KL distillation)

**Goal**: task-specific adaptation. The new modules are already aligned
from stage 1; now we want to:
* adapt the new modules + ViT to the task (e.g. document VQA, chart
  understanding),
* keep the LLM from catastrophically forgetting its base capabilities
  (using KL distillation against a frozen teacher).

### 2.1 What is trainable

| Module | State |
|---|---|
| Everything (including LLM) | **Trainable** |
| (Optional) teacher model (loaded alongside) | Frozen, used only for KL |

### 2.2 Hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| LR — vision side | 1e-5 | 1/10 of the warmup LR |
| LR — LLM (`lm_lr`) | 5e-6 | 2-5× lower than the vision LR — this is the **most important knob** for preventing LLM forgetting |
| Weight decay | 0.01 | |
| Warmup ratio | 0.05 | |
| LR schedule | cosine | |
| Per-device batch size | 1 | |
| Gradient accumulation | 8 | |
| Max gradient norm | 1.0 | |
| Gradient checkpointing | on | |
| Epochs | 1-3 | Stop early on plateau |
| Max length | 4096 | |
| KL weight | 0.5 | Try 0.1-1.0 |
| KL temperature | 2.0 | Standard |
| Auxiliary losses | `diversity` (0.01) + `gate_balance` (0.001); `novelty` off | |

### 2.3 Loss

```text
total = lm_loss
      + 0.5  * kl_distill_loss(student_logits, teacher_logits, answer_mask)
      + 0.01 * diversity_loss
      + 0.001 * gate_balance_loss
```

`kl_distill_loss` is computed **only on answer-token positions**
(`answer_mask == 1`), so the student's extra query + lo_merged visual
tokens (which the teacher doesn't have) don't pollute the KL.

### 2.4 Why a teacher?

The teacher is the **original** Qwen3-VL loaded with the same modified
code, but with `model.visual.use_dual_branch = False` so its forward
path uses the standard single-branch (`hi_merged` only). The teacher's
logits give us a "what the model would have said without the dual-branch
adapter" reference. KL distillation then nudges the student not to drift
too far from this baseline on the answer tokens, preventing the LLM
from over-fitting to the vision-side gradients.

### 2.5 Memory

The teacher doubles the GPU memory footprint. For an 8B model on a single
GPU this can be tight; on multi-GPU systems put the teacher on a separate
device:

```python
# (manual edit in scripts/finetune.py if needed)
teacher_model, _, _ = load_model_and_processor(
    args.model_path, dtype=dtype, device_map={"": "cuda:1"}
)
```

For 4B on a single 24-GB GPU with bf16, both models fit comfortably with
gradient checkpointing on.

### 2.6 Save format

`scripts/finetune.py` saves:

* `<output_dir>/final/` — full HF model checkpoint (LoRA-free; everything
  is full rank at this stage).
* `finetune_args.json` — CLI args.

---

## 3. Metrics to watch

`DualBranchTrainer` and `FinetuningTrainer` log these to stdout (and to
`<output_dir>/logs/`) every `logging_steps` steps. The healthy ranges
below assume the values you see have stabilised (i.e. not still
fluctuating wildly in the first 200 steps).

| Metric | Healthy range | Red flag |
|---|---|---|
| `lm` (loss) | Decreasing | Stuck or increasing |
| `div` (cos²(hi, lo)) | < 0.3 | > 0.5 → hi/lo collapsed onto the same features |
| `gate` (balance loss) | ≈ 0 | Spiking → gate drifting from 0.5 |
| `nov` (novelty loss) | ≈ 0 | Spiking → novelty diverging from target norm |
| `kl` (KL distill) | < 0.5 | > 1.0 → student drifting from teacher |
| `gate_mean` | 0.2 – 0.6 | `→ 0` → gate collapsed to "no suppression" |
| | | `→ 1` → gate collapsed to "all suppression" |
| `novelty_norm` | 5 – 30 | < 1 → novelty is noise |
| `hi_lo_cos2` | < 0.3 | > 0.5 → same as `div` |

---

## 4. Training data format

Both scripts read a JSONL file. Each line is one sample:

```json
{
  "image_path": "/abs/path/to/image.jpg",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image"},
        {"type": "text", "text": "Describe this image."}
      ]
    }
  ],
  "response": "A cat sitting on a mat."
}
```

The `messages` list is passed verbatim to
`processor.apply_chat_template(..., add_generation_prompt=True)`, and the
`response` is appended afterwards followed by `<|im_end|>\n`. The
processor automatically:
* expands `<|image_pad|>` to the correct number of placeholder tokens
  (using `image_grid_thw_low` for the dual-branch),
* generates `pixel_values_low` from `pixel_values` via the
  `low_res_downsample_ratio` (default 0.5 → 0.687 dynamically via the
  `token_budget` heuristic).

---

## 5. Common pitfalls

1. **Forgetting to clear `__pycache__` after a code change.** The
   installed `transformers` package caches the compiled modules. After
   editing `model/modeling_qwen3_vl_v2.py`, run:
   ```bash
   rm -rf /opt/anaconda3/envs/<env>/lib/python*/site-packages/transformers/models/qwen3_vl/__pycache__
   ```

2. **Forgetting to init `low_res_merger` from `merger`.** Both
   `warmup.py` and `scripts/finetune.py` call `init_low_res_merger_from_merger`
   automatically. If you skip this, the low-res branch spends the first
   ~200 steps catching up from random init.

3. **bf16 vs fp16 on Mac.** Apple Silicon (MPS) doesn't support bf16
   efficiently. Use fp16 or fp32. The default dtype is bf16 — pass
   `--dtype float16` on Mac.

4. **Teacher loads the dual-branch code by default.** The
   `load_model_and_processor` function injects the modified files; for
   the teacher we want single-branch, so `scripts/finetune.py` explicitly
   sets `teacher_model.model.visual.use_dual_branch = False` after
   loading. **If you copy the loading code elsewhere, remember to do
   this.**

5. **`gradient_checkpointing=True` + LoRA + frozen base.** The frozen
   base model's gradients are blocked, which means gradient
   checkpointing can't backprop through the LoRA adapters. Both
   `warmup.py` and `scripts/finetune.py` call
   `model.enable_input_require_grads()` to fix this. If you write your
   own training loop, remember this.

6. **OOM with `--kl_weight 0.5` and `--gradient_checkpointing` off.** KL
   distillation needs the teacher forward kept in memory. Turn on
   gradient checkpointing or split the teacher onto a separate GPU.

7. **`mm_token_type_ids` mismatch between student and teacher.** The
   student's forward accepts `mm_token_type_ids`; the teacher computes
   it from `image_grid_thw` if not given. `FinetuningTrainer` doesn't
   pass it explicitly, so the teacher re-derives it. This is fine.

---

## 6. Convergence timeline (rough)

| Steps | What's happening |
|---|---|
| 0-200 | gate drifting from 0.12 → ~0.4; novelty norm settling; `hi_lo_cos2` may spike as both summaries start from random |
| 200-1000 | diversity loss decreasing; lm_loss starting to drop; gate stabilising around 0.3-0.5 |
| 1000-3000 | lm_loss plateau; aux losses near zero; model is well-aligned |
| 3000+ | diminishing returns; consider stopping warmup and moving to SFT |

If by step 1000 the aux losses are still in the unhealthy range, **the
warmup isn't converging** — check the data format and the LoRA target
modules first.
