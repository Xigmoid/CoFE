
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from cofe.config import add_config_args, parse_with_config, require_paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cofe.patching import install_user_files
install_user_files()

import hashlib
import importlib
import shutil as _shutil
import transformers as _transformers
_hf_dir = Path(_transformers.__file__).resolve().parent / "models" / "qwen3_vl"
_v2_target = _hf_dir / "modeling_qwen3_vl.py"
_v2_src = PROJECT_ROOT / "model" / "modeling_qwen3_vl_v2.py"
_v2_backup = _hf_dir / f"modeling_qwen3_vl.py.v1bak.{hashlib.md5(str(_hf_dir).encode()).hexdigest()[:8]}"
if _v2_src.exists():
    _v2_backup.parent.mkdir(parents=True, exist_ok=True)
    if not _v2_backup.exists():
        _shutil.copy2(_v2_target, _v2_backup)
    _shutil.copy2(_v2_src, _v2_target)
    _pyc = _hf_dir / "__pycache__"
    if _pyc.exists():
        _shutil.rmtree(_pyc)
    importlib.invalidate_caches()
    for _m in list(sys.modules):
        if "qwen3_vl" in _m:
            del sys.modules[_m]
    print(f"[mini] installed v2 file: {_v2_src} -> {_v2_target}")
else:
    print(f"[mini] WARNING: v2 source not found at {_v2_src}; "
          f"running against v1 install only")

import torch
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments

from cofe.common import (
    DualBranchTrainer,
    DualBranchVLDataset,
    dual_branch_collate,
    freeze_for_warmup,
    init_low_res_merger_from_merger,
    load_jsonl,
    load_model_and_processor,
)

def build_lora_config(
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=(
            r".*visual\.low_res_blocks\.\d+\.attn\.(qkv|proj)$"
        ),
    )

def subsample_jsonl(src: str, dst: str, n: int, seed: int = 0) -> int:
    n_written = 0
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            fout.write(line + "\n")
            n_written += 1
            if n_written >= n:
                break
    return n_written

def verify_full_model_on_disk(ckpt_dir: Path) -> dict:
    results = {}
    cfg = ckpt_dir / "config.json"
    results["config.json exists"] = cfg.exists()
    if cfg.exists():
        try:
            with open(cfg) as f:
                results["config.json has model_type"] = "model_type" in json.load(f)
        except Exception as e:
            results[f"config.json readable"] = f"FAIL: {e!r}"
    weights = [(ckpt_dir / f"model.{ext}") for ext in ("safetensors", "bin")]
    results["model weights exist"] = any(p.exists() for p in weights)
    results["processor_config.json exists"] = (ckpt_dir / "processor_config.json").exists()
    return results

def main():
    parser = argparse.ArgumentParser(
        description="Mini warmup (~30 min) — sanity-check the dual-branch "
                    "pipeline end-to-end before committing to a 6h run.",
    )
    parser.add_argument(
        "--model_path", default=None,
        help="Base <base_model_name> path.",
    )
    parser.add_argument(
        "--data_path", default=None,
        help="Source JSONL. If it has more than --n_samples rows we "
             "auto-subsample to a tiny file under --output_dir.",
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Where to put the tiny JSONL + the saved final/ + the "
             "dropped-sample manifest. Default is /tmp to avoid "
             "filling the shared storage quota.",
    )
    parser.add_argument("--n_samples", type=int, default=1000,
                        help="Number of training samples to use.")
    parser.add_argument("--max_steps", type=int, default=100,
                        help="Hard cap on training steps.")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save_steps", type=int, default=50,
                        help="Save a merged-model checkpoint at these steps.")
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--gate_warmup_steps", type=int, default=50,
        help="Disable the gate_balance aux loss for this many steps. "
             "Default is half of --max_steps so the gate gets a chance "
             "to drift up from its init (~0.12) but aux still kicks in.",
    )
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--inference_after", action="store_true",
        help="After training, run a 3-sample greedy inference to make "
             "sure the output is non-degenerate (not a single-token "
             "loop). Recommended: ON for every mini run.",
    )
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/mini_warmup.yaml')
    require_paths(args, ['model_path', 'data_path', 'output_dir'])
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    os.makedirs(args.output_dir, exist_ok=True)
    t_start = time.time()

    tiny_jsonl = os.path.join(args.output_dir, f"tiny_{args.n_samples}.jsonl")
    n_written = subsample_jsonl(args.data_path, tiny_jsonl, args.n_samples)
    print(f"[mini] wrote {n_written} samples to {tiny_jsonl}")
    if n_written < args.n_samples:
        print(f"[mini] ⚠ only {n_written} rows in source JSONL; using all of them")

    print(f"[mini] loading model from {args.model_path} (dtype={args.dtype}) ...")
    model, processor, _ = load_model_and_processor(
        args.model_path, dtype=dtype, device_map=args.device_map
    )
    init_low_res_merger_from_merger(model)
    counts = freeze_for_warmup(model)
    print(
        f"[mini] params: trainable={counts['trainable']/1e6:.2f}M, "
        f"frozen={counts['frozen']/1e6:.2f}M"
    )

    visual = model.model.visual
    print("[mini] hyperparams:")
    print(f"  visual.use_dual_branch            = {visual.use_dual_branch}")
    print(f"  visual.num_query_tokens           = {visual.num_query_tokens}")
    print(f"  visual.low_res_spatial_merge_size = {visual.low_res_spatial_merge_size}")
    print(f"  processor.token_budget            = {processor.token_budget}")
    print(f"  processor.low_res_downsample_ratio= {processor.low_res_downsample_ratio}")

    lora_cfg = build_lora_config(args.lora_rank, args.lora_alpha, args.lora_dropout)
    model = get_peft_model(model, lora_cfg)
    re_enabled = 0
    for n, p in model.named_parameters():
        if ("query_extractor" in n) or ("low_res_merger" in n):
            p.requires_grad = True
            re_enabled += p.numel()
    print(f"[mini] re-enabled {re_enabled/1e6:.2f}M new-module params")

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("[mini] gradient checkpointing enabled")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"[mini] FINAL params: trainable={trainable/1e6:.2f}M, "
        f"frozen={frozen/1e6:.2f}M, total={(trainable+frozen)/1e9:.3f}B"
    )

    samples = load_jsonl(tiny_jsonl)
    train_dataset = DualBranchVLDataset(
        samples=samples, processor=processor, max_length=2048,
        verify_images=True, verify_sample_size=-1, drop_bad=True,
        dropped_log_path=os.path.join(args.output_dir, "dropped_samples.jsonl"),
    )
    print(f"[mini] dataset: {len(train_dataset)} (after dropping bad samples)")

    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        num_train_epochs=99,
        max_steps=args.max_steps,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=(args.dtype == "bfloat16" and use_cuda),
        fp16=(args.dtype == "float16" and use_cuda),
        use_cpu=not use_cuda,
        gradient_checkpointing=args.gradient_checkpointing,
        max_grad_norm=1.0,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_steps=args.logging_steps,
        logging_dir=os.path.join(args.output_dir, "logs"),
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
    )

    trainer = DualBranchTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=dual_branch_collate,
        loss_schedule="warmup",
        gate_warmup_steps=args.gate_warmup_steps,
    )

    print(f"[mini] starting training: max_steps={args.max_steps}, "
          f"effective_batch={args.batch_size * args.grad_accum}")
    train_begin = time.time()
    trainer.train()
    train_elapsed = time.time() - train_begin
    print(f"[mini] training took {train_elapsed/60:.1f} min")

    final_dir = Path(args.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    print(f"[mini] saving LoRA-Adapter checkpoint to {final_dir} ...")
    model.save_pretrained(final_dir, safe_serialization=True)
    processor.save_pretrained(final_dir)
    print(f"[mini] done. Saved to {final_dir}")
    print(f"  - LoRA deltas live in `*.attn.qkv.lora_A` / `*.lora_B` "
          f"under visual.low_res_blocks.*")
    print(f"  - new dual-branch modules (query_extractor / low_res_merger / "
          f"deepstack_*) are saved alongside")

    print()
    print("[mini] verifying saved checkpoint:")
    results = verify_full_model_on_disk(final_dir)
    all_ok = True
    for check, status in results.items():
        ok = status is True
        all_ok &= ok
        print(f"  [{'OK' if ok else 'FAIL'}] {check}: {status}")
    if not all_ok:
        print(f"[mini] ⚠ save verification FAILED — do NOT scale up to a "
              f"full warmup run until this is fixed.")
    else:
        print(f"[mini] ✓ save verification passed — full model is on disk")

    if args.inference_after:
        print()
        print("[mini] running 3-sample inference sanity check ...")
        try:
            from cofe.viz import (
                build_lo_res_smart, truncate_for_display, colour_diff,
            )
            from PIL import Image
            model.eval()
            rng = random.Random(0)
            picked = rng.sample(list(train_dataset.samples), min(3, len(train_dataset.samples)))
            for i, sample in enumerate(picked):
                try:
                    image = Image.open(sample.image_path).convert("RGB")
                    lo_image = build_lo_res_smart(processor, image)
                    prompt_text = processor.apply_chat_template(
                        sample.messages, tokenize=False, add_generation_prompt=True
                    )
                    text_in, vis_in = processor(
                        text=[prompt_text], images=[image], images_low=[lo_image],
                        return_tensors="pt", padding=True, truncation=True,
                    )
                    text_in = {k: v.to(model.device) for k, v in text_in.items()
                               if torch.is_tensor(v)}
                    vis_in = {k: v.to(model.device) for k, v in vis_in.items()
                              if torch.is_tensor(v)}
                    inputs = {**text_in, **vis_in}
                    with torch.no_grad():
                        gen = model.generate(
                            **inputs, max_new_tokens=64,
                            do_sample=False, num_beams=1,
                        )
                    prompt_len = text_in["input_ids"].shape[1]
                    output = processor.tokenizer.decode(
                        gen[0, prompt_len:], skip_special_tokens=True
                    )
                    gt = sample.response.strip()
                    pred = output.strip()
                    print(f"  sample {i+1}: {truncate_for_display(gt, 60)!r}")
                    print(f"  output  : {truncate_for_display(pred, 60)!r}")
                    if not pred:
                        print("  ⚠ empty output — model produced nothing")
                    elif len(set(pred.split())) <= 2 and len(pred.split()) > 4:
                        print(f"  ⚠ output looks like a loop "
                              f"({len(pred.split())} tokens, "
                              f"{len(set(pred.split()))} unique)")
                    print()
                except Exception as e:
                    print(f"  sample {i+1}: ERROR {type(e).__name__}: {e}")
        except Exception as e:
            print(f"[mini] inference sanity check failed: {type(e).__name__}: {e}")

    total_elapsed = time.time() - t_start
    print()
    print("=" * 78)
    print(f" mini_warmup done: {total_elapsed/60:.1f} min total ".center(78, "="))
    print("=" * 78)
    print(f"  ckpt: {final_dir}")
    print(f"  samples: {len(train_dataset)} (after drop)")
    print(f"  max_steps: {args.max_steps}")
    print(f"  save verify: {'PASS' if all_ok else 'FAIL'}")
    if all_ok and args.inference_after:
        print()
        print("  If the outputs above are NON-DEGENERATE (i.e., not a single-")
        print("  token loop, and the loss curve in the training log decreased),")
        print("  this script is a viable smoke-test for the full warmup.py.")
        print()
        print("  To scale up, run warmup.py with the same config but:")
        print("    --n_samples  (use your full JSONL)")
        print("    --max_steps 750")
        print("    --batch_size 4 --grad_accum 16")
        print("    --output_dir <path_to_home_dir>    (avoid filling the shared storage quota)")

if __name__ == "__main__":
    main()
