
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cofe.config import add_config_args, parse_with_config, require_paths


from cofe.patching import install_user_files
install_user_files()

import hashlib
import importlib
import shutil
import transformers as _transformers

_hf_dir = Path(_transformers.__file__).resolve().parent / "models" / "qwen3_vl"
_v2_target = _hf_dir / "modeling_qwen3_vl.py"
_v2_src = PROJECT_ROOT / "model" / "modeling_qwen3_vl_v2.py"
_v2_backup = _hf_dir / f"modeling_qwen3_vl.py.v1bak.{hashlib.md5(str(_hf_dir).encode()).hexdigest()[:8]}"
if _v2_src.exists():
    _v2_backup.parent.mkdir(parents=True, exist_ok=True)
    if not _v2_backup.exists():
        shutil.copy2(_v2_target, _v2_backup)
    shutil.copy2(_v2_src, _v2_target)
    _pyc = _hf_dir / "__pycache__"
    if _pyc.exists():
        shutil.rmtree(_pyc)
    importlib.invalidate_caches()
    for _m in list(sys.modules):
        if "qwen3_vl" in _m:
            del sys.modules[_m]
    print(f"[inference-v2] installed v2 file: {_v2_src} -> {_v2_target}")
else:
    print(f"[inference-v2] WARNING: v2 source not found at {_v2_src}; "
          f"running against v1 install only")

import torch
from PIL import Image

from cofe.common import (
    load_jsonl,
    load_model_and_processor,
)

def build_lo_res_smart(processor, image: Image.Image) -> Image.Image:
    try:
        probe = processor(
            text=[""], images=[image],
            return_tensors="pt", padding=False, truncation=False,
        )
        if isinstance(probe, tuple):
            _text_in, vis_in = probe
        else:
            vis_in = probe
        return processor.build_low_res_images(
            [image], image_grid_thw=vis_in["image_grid_thw"]
        )[0]
    except (AttributeError, Exception) as e:
        warnings.warn(
            f"smart-path lo-res build failed ({type(e).__name__}: {e}); "
            f"falling back to fixed-ratio _build_low_res_pil(0.5)."
        )
        return processor._build_low_res_pil(
            image, processor.low_res_downsample_ratio
        )

def truncate_for_display(text: str, max_chars: int = 200) -> str:
    text = text.strip().replace("\n", " ⏎ ")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"

def main():
    parser = argparse.ArgumentParser(
        description="Run greedy inference on a few training samples to "
                    "sanity-check the trained v2 dual-branch model.",
    )
    parser.add_argument(
        "--ckpt_dir", required=False,
        default=None,
        help="Directory with the v2 saved checkpoint. Must contain "
             "`config.json` + `model.safetensors` + processor files "
             "(mini_warmup writes this layout via "
             "`merge_and_unload()` + `save_pretrained()`).",
    )
    parser.add_argument(
        "--data_path", required=False,
        default=None,
    )
    parser.add_argument("--n_samples", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_jsonl", default=None)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--dtype", default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/config.yaml', section="inference")
    require_paths(args, ['ckpt_dir', 'data_path'])
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    ckpt = Path(args.ckpt_dir)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint dir {ckpt} does not exist. Did mini_warmup.py "
            f"finish? Check the `output_dir` and `final/` subdir."
        )
    has_full = (ckpt / "config.json").exists() and any(
        (ckpt / f"model.{ext}").exists() for ext in ("safetensors", "bin")
    )
    if not has_full:
        raise FileNotFoundError(
            f"{ckpt} does NOT contain a full model (no `config.json` + "
            f"`model.safetensors`). v2 inference needs the merged full "
            f"checkpoint produced by mini_warmup.py. Re-run mini_warmup "
            f"to produce one, or check that the save step actually "
            f"wrote weights (look for `[mini] done. Saved to ...`)."
        )

    use_peft_adapter = (not has_full) and has_adapter
    if use_peft_adapter:
        pass

    if use_peft_adapter:
        print(f"[inference-v2] loading BASE {args.base_model} + "
              f"adapter from {ckpt} ...")
    else:
        print(f"[inference-v2] loading FULL model from {ckpt} "
          f"(dtype={args.dtype}) ...")
    model, processor, _ = (None, None, None)
    if use_peft_adapter:
        from transformers import (
            AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration,
        )
        base = args.base_model
        print(f"  - base model: {base}")
        config = AutoConfig.from_pretrained(base, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
        try:
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(
                base, config=config, torch_dtype=dtype,
                device_map=args.device_map, trust_remote_code=True,
                low_cpu_mem_usage=True, strict=False,
            )
        except TypeError:
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(
                base, config=config, torch_dtype=dtype,
                device_map=args.device_map, trust_remote_code=True,
                strict=False,
            )
        print(f"  - base loaded ({sum(p.numel() for p in base_model.parameters())/1e9:.2f}B params)")

        from peft import PeftModel
        model = PeftModel.from_pretrained(
            base_model, str(ckpt), adapter_name="default",
        )
        print(f"  - peft adapter loaded; trainable: "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

        re_enabled = 0
        for n, p in model.named_parameters():
            if ("query_extractor" in n) or ("low_res_merger" in n) or ("lo_out_norm" in n):
                p.requires_grad = False
                re_enabled += p.numel()
        print(f"  - re-enabled (kept) {re_enabled/1e6:.2f}M new-module params")

        print("  - merging LoRA into base for inference ...")
        model = model.merge_and_unload()
    else:
        model, processor, _ = load_model_and_processor(
            str(ckpt), dtype=dtype, device_map=args.device_map,
        )
    model.eval()

    samples = load_jsonl(args.data_path)
    n = len(samples)
    if n == 0:
        raise RuntimeError(f"No samples loaded from {args.data_path}")
    k = min(args.n_samples, n)
    rng = random.Random(args.seed)
    picked = rng.sample(samples, k)
    print(f"[inference-v2] loaded {n} samples, picked {k} (seed={args.seed})")
    print(f"[inference-v2] device={next(model.parameters()).device}, "
          f"max_new_tokens={args.max_new_tokens}")

    results: list[dict] = []
    correct = 0
    for i, sample in enumerate(picked):
        print()
        print("=" * 78)
        print(f" sample {i + 1}/{k}: {sample.image_path} ".center(78, "="))
        print("=" * 78)

        try:
            image = Image.open(sample.image_path).convert("RGB")
        except (FileNotFoundError, Exception) as e:
            print(f"  ⚠ cannot open image: {type(e).__name__}: {e}; "
                  f"skipping sample")
            continue
        lo_image = build_lo_res_smart(processor, image)

        prompt_text = processor.apply_chat_template(
            sample.messages, tokenize=False, add_generation_prompt=True
        )

        text_in, vis_in = processor(
            text=[prompt_text],
            images=[image],
            images_low=[lo_image],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        text_in = {k: v.to(model.device) for k, v in text_in.items()
                   if torch.is_tensor(v)}
        vis_in = {k: v.to(model.device) for k, v in vis_in.items()
                  if torch.is_tensor(v)}
        inputs = {**text_in, **vis_in}

        if "mm_token_type_ids" not in inputs:
            image_token_id = getattr(
                getattr(processor, "tokenizer", None), "image_token_id", None,
            ) or getattr(processor, "image_token_id", None)
            if image_token_id is None:
                image_token_id = 151655
            inputs["mm_token_type_ids"] = (
                inputs["input_ids"] == image_token_id
            ).long()

        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
            )

        prompt_len = text_in["input_ids"].shape[1]
        new_tokens = gen[0, prompt_len:]
        first_ids = new_tokens[:8].tolist()
        eos_id = getattr(model.generation_config, "eos_token_id", None) or getattr(
            getattr(processor, "tokenizer", None), "eos_token_id", None
        )
        print(f"  📊 first 8 token IDs: {first_ids}  (eos={eos_id})")
        if first_ids and eos_id is not None and first_ids[0] == eos_id:
            print(f"  ⚠ model outputs EOS immediately — mm_token_type_ids "
                  f"or vision features may still be broken")
        output = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        gt = sample.response.strip()
        pred = output.strip()
        match_exact = (gt == pred)
        if match_exact:
            correct += 1
        print(f"  GROUND TRUTH : {truncate_for_display(gt)!r}")
        print(f"  MODEL OUTPUT : {truncate_for_display(pred)!r}")

        results.append({
            "image_path": sample.image_path,
            "ground_truth": gt,
            "model_output": pred,
            "exact_match": match_exact,
        })

    print()
    print("=" * 78)
    print(f" Summary: {correct}/{len(results)} exact match "
          f"({correct / max(len(results), 1) * 100:.1f}%) ")
    print("=" * 78)

    if args.output_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)) or ".",
                    exist_ok=True)
        with open(args.output_jsonl, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[inference-v2] wrote {len(results)} result(s) to {args.output_jsonl}")

if __name__ == "__main__":
    main()
