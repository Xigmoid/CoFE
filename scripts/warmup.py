
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cofe.config import add_config_args, parse_with_config, require_paths


from cofe.patching import install_user_files, restore_upstream
install_user_files()

import torch
from transformers import TrainerCallback, TrainingArguments

from cofe.common import (
    DualBranchTrainer,
    DualBranchVLDataset,
    dual_branch_collate,
    freeze_for_warmup_v2,
    init_low_res_merger_from_merger,
    load_jsonl,
    load_model_and_processor,
    training_args_kwargs,
)

DEFAULT_LORA_RANK = 64

def verify_full_model_on_disk(ckpt_dir: Path) -> dict:
    """Cheap on-disk sanity checks for a merged checkpoint directory."""
    results = {}
    cfg = ckpt_dir / "config.json"
    results["config.json exists"] = cfg.exists()
    if cfg.exists():
        try:
            with open(cfg) as f:
                results["config.json has model_type"] = (
                    "model_type" in json.load(f)
                )
        except Exception as e:
            results["config.json readable"] = f"FAIL: {e!r}"
    weights = [(ckpt_dir / f"model.{ext}") for ext in ("safetensors", "bin")]
    results["model weights exist"] = any(p.exists() for p in weights)
    results["processor files exist"] = any(
        (ckpt_dir / name).exists()
        for name in ("processor_config.json", "preprocessor_config.json",
                     "tokenizer_config.json")
    )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1 (v2): branch-gated single LoRA on ViT + "
                    "new modules full-rank."
    )
    parser.add_argument(
        "--model_path", required=False,
        default=None,
        help="Path to the local Qwen3-VL-Instruct checkpoint "
             "(with safetensors / .bin weights).",
    )
    parser.add_argument(
        "--data_path", required=False,
        default=None,
        help="Path to a JSONL file with `image_path` / `messages` / "
             "`response` per line.",
    )
    parser.add_argument(
        "--output_dir", required=False,
        default=None,
        help="Where to save the v2 warmup checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--n_samples", type=int, default=-1)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument(
        "--lora_rank", type=int, default=16,
        help="peft LoRA rank on visual.low_res_blocks attention linears "
             "(default 16).",
    )
    parser.add_argument(
        "--lora_alpha", type=int, default=32,
        help="peft LoRA alpha (default: 2 * rank, i.e. scaling=2.0).",
    )
    parser.add_argument(
        "--lora_dropout", type=float, default=0.05,
        help="peft LoRA dropout (default 0.05).",
    )
    parser.add_argument(
        "--lora_branch", default="lo",
        choices=["lo", "hi", "both"],
        help="Which ViT branch(es) get the peft LoRA adapter.\n"
             "  lo   — only `visual.low_res_blocks.*.attn.{qkv,proj}` "
             "(current default; the v2 design)\n"
             "  hi   — only `visual.blocks.*.attn.{qkv,proj}` (the original "
             "high-res branch)\n"
             "  both — LoRA on both ModuleLists (2x the LoRA params, "
             "shared adapter key prefix per branch)\n"
             "New modules (`query_extractor` / `low_res_merger` / "
             "`lo_out_norm`) are ALWAYS full-rank trainable regardless of "
             "this flag — they're the dual-branch interface and are "
             "not LoRA-able.",
    )
    parser.add_argument(
        "--gate_warmup_steps", type=int, default=500,
    )
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--skip_save", action="store_true",
        help="If set, skip the model checkpoint and processor save at "
             "<output_dir>/final. By default (no flag), training saves "
             "the model after training finishes.",
    )
    parser.add_argument(
        "--log_dir", default=None,
        help="Where Trainer writes TensorBoard events + the "
             "per-step `train.log`. Default: <output_dir>/logs. ",
    )
    parser.add_argument(
        "--inference_after", action="store_true",
        help="After training and saving, run a 3-sample greedy inference "
             "to verify the output is non-degenerate. Recommended ON.",
    )
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/config.yaml',
                             section="warmup")
    require_paths(args, ['model_path', 'data_path', 'output_dir'])
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[warmup] Loading model from {args.model_path} "
          f"(dtype={args.dtype}, lora_rank={args.lora_rank}) ...")
    model, processor, _ = load_model_and_processor(
        args.model_path, dtype=dtype, device_map=args.device_map,
    )
    init_low_res_merger_from_merger(model)
    counts = freeze_for_warmup_v2(model)
    print(
        f"[warmup] params after freeze: "
        f"trainable={counts['trainable']/1e6:.2f}M, "
        f"frozen={counts['frozen']/1e6:.2f}M"
    )

    print("[warmup] model + processor hyperparams:")
    try:
        visual = model.model.visual
        vcfg = visual.config
        print(f"  -- model.visual --")
        print(f"    use_dual_branch              = {getattr(visual, 'use_dual_branch', None)}")
        print(f"    num_query_tokens             = {getattr(visual, 'num_query_tokens', None)}")
        print(f"    low_res_spatial_merge_size   = {getattr(visual, 'low_res_spatial_merge_size', None)}")
        print(f"    spatial_merge_size           = {getattr(visual, 'spatial_merge_size', None)}")
        print(f"    depth                        = {vcfg.depth}")
        print(f"    embed_dim / out_hidden_size  = {vcfg.hidden_size} / {vcfg.out_hidden_size}")
        print(f"    low_res_blocks present       = {hasattr(visual, 'low_res_blocks')}")
        print(f"  -- processor --")
        print(f"    use_dual_branch              = {getattr(processor, 'use_dual_branch', None)}")
        print(f"    num_query_tokens             = {getattr(processor, 'num_query_tokens', None)}")
        print(f"    low_res_spatial_merge_size   = {getattr(processor, 'low_res_spatial_merge_size', None)}")
        print(f"    low_res_downsample_ratio     = {getattr(processor, 'low_res_downsample_ratio', None)}")
        print(f"    token_budget                 = {getattr(processor, 'token_budget', None)}")
    except Exception as e:
        print(f"  ⚠ could not dump hyperparams: {type(e).__name__}: {e!r}")

    if args.lora_branch == "lo":
        target_re = r".*visual\.low_res_blocks\.\d+\.attn\.(qkv|proj)$"
        branch_label = "visual.low_res_blocks (lo branch)"
    elif args.lora_branch == "hi":
        target_re = r".*visual\.blocks\.\d+\.attn\.(qkv|proj)$"
        branch_label = "visual.blocks (hi branch)"
    else:
        target_re = r".*visual\.(blocks|low_res_blocks)\.\d+\.attn\.(qkv|proj)$"
        branch_label = "both blocks and low_res_blocks (hi + lo)"
    from peft import LoraConfig, get_peft_model
    peft_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_re,
    )
    print(f"[warmup] Wrapping model with peft "
          f"(rank={args.lora_rank}, alpha={args.lora_alpha}, "
          f"dropout={args.lora_dropout}) on {branch_label} ...")
    model = get_peft_model(model, peft_cfg)

    re_enabled = 0
    for n, p in model.named_parameters():
        if ("query_extractor" in n) or ("low_res_merger" in n) or ("lo_out_norm" in n):
            p.requires_grad = True
            re_enabled += p.numel()
    print(f"[warmup] re-enabled {re_enabled/1e6:.2f}M new-module params "
          f"(query_extractor + low_res_merger + lo_out_norm)")

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("[warmup] gradient checkpointing enabled")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    lora_only = sum(
        p.numel() for n, p in model.named_parameters()
        if ("lora_A" in n or "lora_B" in n) and p.requires_grad
    )
    print(
        f"[warmup] final: trainable={trainable/1e6:.2f}M, "
        f"frozen={frozen/1e6:.2f}M, trainable_lora={lora_only/1e6:.2f}M"
    )

    samples = load_jsonl(args.data_path)
    if args.n_samples and args.n_samples > 0:
        samples = samples[: args.n_samples]
    print(f"[warmup] loaded {len(samples)} samples from {args.data_path} "
          f"(n_samples cap={args.n_samples})")
    train_dataset = DualBranchVLDataset(
        samples=samples,
        processor=processor,
        max_length=args.max_length,
        verify_images=True,
        verify_sample_size=-1,
        drop_bad=True,
        dropped_log_path=os.path.join(args.output_dir, "dropped_samples.jsonl"),
    )

    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        **training_args_kwargs(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type="cosine",
            bf16=(args.dtype == "bfloat16" and use_cuda),
            fp16=(args.dtype == "float16" and use_cuda),
            use_cpu=not use_cuda,
            gradient_checkpointing=args.gradient_checkpointing,
            max_grad_norm=args.max_grad_norm,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            logging_steps=args.logging_steps,
            logging_dir=args.log_dir or os.path.join(args.output_dir, "logs"),
            report_to=["tensorboard"],
            disable_tqdm=False,
            remove_unused_columns=False,
            dataloader_num_workers=2,
            ddp_find_unused_parameters=False,
        ),
    )

    import json as _json_v2

    class _JsonlStepLogV2(TrainerCallback):
        def __init__(self, log_path: Path):
            self.log_path = Path(log_path)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.log_path, "a", buffering=1)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            entry = {"step": state.global_step, **logs}
            self._fh.write(_json_v2.dumps(entry) + "\n")

        def on_train_end(self, args, state, control, **kwargs):
            try:
                self._fh.close()
            except Exception:
                pass

    log_dir_v2 = args.log_dir or os.path.join(args.output_dir, "logs")
    log_path_v2 = Path(log_dir_v2) / "train.log"
    log_callback_v2 = _JsonlStepLogV2(log_path_v2)
    print(f"[warmup] step-log -> {log_path_v2}")

    trainer = DualBranchTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=dual_branch_collate,
        loss_schedule="warmup",
        gate_warmup_steps=args.gate_warmup_steps,
        callbacks=[log_callback_v2],
    )

    print("[warmup] starting training ...")
    t_start = time.time()
    trainer.train()

    final_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    all_ok = True
    if args.skip_save:
        print("[warmup] --skip_save set, skipping model checkpoint and "
              "processor save. Training finished.")
    else:
        print(f"[warmup] merging LoRA into base for self-contained save ...")
        model = model.merge_and_unload()
        print(f"[warmup] saving merged model to {final_dir} ...")
        model.save_pretrained(final_dir, safe_serialization=True)
        processor.save_pretrained(final_dir)
        with open(os.path.join(final_dir, "warmup_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        print(f"[warmup] done. Saved to {final_dir}")
        print(f"[warmup] -> Inference: python scripts/run_inference.py "
              f"--ckpt_dir {final_dir}")

        print()
        print("[warmup] verifying saved checkpoint:")
        results = verify_full_model_on_disk(Path(final_dir))
        for check, status in results.items():
            ok = status is True
            all_ok &= ok
            print(f"  [{'OK' if ok else 'FAIL'}] {check}: {status}")
        if not all_ok:
            print("[warmup] ⚠ save verification FAILED — do NOT scale up "
                  "until this is fixed.")
        else:
            print("[warmup] ✓ save verification passed — full model on disk")

    if args.inference_after and not args.skip_save:
        print()
        print("[warmup] running 3-sample inference sanity check ...")
        try:
            import random
            from cofe.viz import build_lo_res_smart, truncate_for_display
            from PIL import Image
            model.eval()
            rng = random.Random(0)
            picked = rng.sample(
                list(train_dataset.samples), min(3, len(train_dataset.samples))
            )
            for i, sample in enumerate(picked):
                try:
                    image = Image.open(sample.image_path).convert("RGB")
                    lo_image = build_lo_res_smart(processor, image)
                    prompt_text = processor.apply_chat_template(
                        sample.messages, tokenize=False, add_generation_prompt=True,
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
            print(f"[warmup] inference sanity check failed: "
                  f"{type(e).__name__}: {e}")

    elapsed = time.time() - t_start
    print()
    print("=" * 78)
    print(f" warmup done: {elapsed/60:.1f} min total ".center(78, "="))
    print("=" * 78)
    print(f"  ckpt: {final_dir}")
    print(f"  save verify: {'PASS' if all_ok else 'FAIL/SKIPPED'}")

if __name__ == "__main__":
    try:
        main()
    finally:
        restore_upstream()
