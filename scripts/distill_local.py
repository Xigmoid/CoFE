
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from cofe.config import add_config_args, parse_with_config, require_paths
from glob import glob

import torch
import torch.nn.functional as F
from contextlib import nullcontext as _nullcontext
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
try:
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    _HAS_FSDP = True
except Exception:
    FSDP = None
    MixedPrecision = None
    ShardingStrategy = None
    transformer_auto_wrap_policy = None
    _HAS_FSDP = False
from PIL import Image
import fitz

def render_pdf_page(pdf_path: str, page_num: int, dpi: int) -> Image.Image:
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_num)
    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img

class ManifestDataset(Dataset):
    def __init__(self, data_pattern: str, max_samples: int = 0):
        self.records = []
        n_bad_pdf = 0
        n_bad_page = 0
        n_missing_text = 0
        n_lines_scanned = 0
        file_paths = glob(data_pattern)
        if not file_paths:
            raise ValueError(f"No files found matching pattern: {data_pattern}")

        cap = max_samples if (isinstance(max_samples, int) and max_samples > 0) else None

        for file_path in sorted(file_paths):
            if cap is not None and len(self.records) >= cap:
                break
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    n_lines_scanned += 1
                    if cap is not None and len(self.records) >= cap:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    pdf_path = rec.get("pdf_file")
                    page = rec.get("page")
                    text = rec.get("text")

                    if not pdf_path or not isinstance(pdf_path, str):
                        n_bad_pdf += 1
                        continue
                    if not os.path.isfile(pdf_path):
                        n_bad_pdf += 1
                        continue
                    if not isinstance(page, int) or page < 0:
                        n_bad_page += 1
                        continue
                    if not text or not isinstance(text, str):
                        n_missing_text += 1
                        continue

                    try:
                        doc = fitz.open(pdf_path)
                        if page >= doc.page_count:
                            n_bad_page += 1
                            doc.close()
                            continue
                        doc.close()
                    except Exception:
                        n_bad_pdf += 1
                        continue

                    rec["gt_answer"] = text
                    self.records.append(rec)

        total_dropped = n_bad_pdf + n_bad_page + n_missing_text
        cap_note = f" (capped at {cap})" if cap is not None else ""
        if total_dropped > 0:
            print(f"[data ] dropped {n_bad_pdf} invalid PDFs, {n_bad_page} invalid pages, "
                  f"{n_missing_text} missing text -> {len(self.records)} usable{cap_note}",
                  flush=True)
        else:
            print(f"[data ] loaded {len(self.records)} samples{cap_note} "
                  f"(scanned {n_lines_scanned} lines)", flush=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]

def identity_collate(batch):
    return batch

def build_messages(record: dict, prompt_template: str, image: Image.Image = None) -> list[dict]:
    user_text = prompt_template
    content = []
    if image:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": user_text})
    
    return [{
        "role": "user",
        "content": content,
    }]

DEFAULT_OCR_PROMPT = "Please transcribe all text from this document image exactly as it appears."

DEFAULT_REASONING_PROMPT = (
    "You are a document understanding assistant. "
    "Read the document image carefully and answer the question.\n"
    "Format your response EXACTLY as:\n"
    "<think>your step-by-step reasoning here</think>"
    "<answer>your concise final answer here</answer>\n\n"
    "Question: {question}"
)

def format_assistant_response(gt_answer: str, think: str = "") -> str:
    return gt_answer

def parse_think_and_answer(text: str) -> tuple[str, str]:
    import re
    think_match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    ans_match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    think = think_match.group(1).strip() if think_match else ""
    answer = ans_match.group(1).strip() if ans_match else text.strip()
    return think, answer

def _resolve_vl_model_class():
    import transformers
    for name in ("AutoModelForVision2Seq", "AutoModelForImageTextToText"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls, name
    for name in (
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
    ):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls, name
    raise ImportError(
        "No suitable Qwen-VL class found in this transformers version. "
        "Please upgrade transformers (>=4.46) or check the model id."
    )

def load_model(model_path: str, device: str, dtype: torch.dtype,
               attn_impl: str = "flash_attention_2"):
    from transformers import AutoProcessor
    model_cls, cls_name = _resolve_vl_model_class()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = model_cls.from_pretrained(
            model_path, torch_dtype=dtype, trust_remote_code=True,
            attn_implementation=attn_impl,
        )
    except (ImportError, ValueError, TypeError) as e:
        if attn_impl == "flash_attention_2":
            print(f"[warn] flash_attention_2 unavailable ({type(e).__name__}: {e}); "
                  f"falling back to sdpa", flush=True)
            model = model_cls.from_pretrained(
                model_path, torch_dtype=dtype, trust_remote_code=True,
                attn_implementation="sdpa",
            )
        else:
            raise
    model = model.to(device)
    print(f"[model] using HF class {cls_name}", flush=True)
    return model, processor

def _find_decoder_layer_class(model) -> "type | None":
    candidates = ("Qwen2DecoderLayer", "Qwen3DecoderLayer",
                  "LlamaDecoderLayer", "GlmDecoderLayer")
    seen: set[type] = set()
    for m in model.modules():
        cls = type(m)
        if cls in seen:
            continue
        seen.add(cls)
        if cls.__name__ in candidates:
            return cls
        if cls.__name__.endswith("DecoderLayer"):
            return cls
    return None

def build_mm_token_type_ids(input_ids: torch.Tensor, processor) -> torch.Tensor:
    out = torch.zeros_like(input_ids, dtype=torch.int32)
    tok = processor.tokenizer
    img_id = tok.convert_tokens_to_ids("<|image_pad|>")
    vid_id = tok.convert_tokens_to_ids("<|video_pad|>")
    if img_id is not None and img_id != tok.unk_token_id:
        out[input_ids == img_id] = 1
    if vid_id is not None and vid_id != tok.unk_token_id:
        out[input_ids == vid_id] = 2
    return out

def gather_image_token_ids(processor) -> set[int]:
    candidates = ["<|image_pad|>", "<|image_start|>", "<|image_end|>",
                  "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
                  "<image>", "<image_pad>"]
    ids: set[int] = set()
    tok = processor.tokenizer
    for s in candidates:
        try:
            tid = tok.convert_tokens_to_ids(s)
            if tid is not None and tid != tok.unk_token_id:
                ids.add(int(tid))
        except Exception:
            pass
    if hasattr(processor, "image_token") and processor.image_token:
        try:
            tid = tok.convert_tokens_to_ids(processor.image_token)
            if tid is not None and tid != tok.unk_token_id:
                ids.add(int(tid))
        except Exception:
            pass
    return ids

def _set_image_max_side(processor, max_side: int) -> None:
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is None:
        return
    px = max_side * max_side
    size = getattr(img_proc, "size", None)
    if size is None:
        if hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = px
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = px
        return
    size["shortest_edge"] = px
    size["longest_edge"] = px

@dataclass
class OPDCfg:
    max_new_tokens: int = 1024
    sampling_temperature: float = 1.0
    kl_temperature: float = 1.0
    grad_clip: float = 1.0
    image_token_ids: tuple[int, ...] = ()
    kl_mode: str = "reverse"
    sft_alpha: float = 0.0
    kl_topk: int = 0
    teacher_render_dpi: int = 100
    student_render_dpi: int = 40
    student_sharded: bool = False

def token_kl(shift_teacher: torch.Tensor, shift_student: torch.Tensor, mode: str,
             k: int = 0):
    if mode not in {"reverse", "forward"}:
        raise ValueError(f"kl_mode must be reverse|forward, got {mode!r}")
    if shift_teacher.device != shift_student.device:
        shift_teacher = shift_teacher.to(shift_student.device)

    if k and k > 0:
        topk_vals, topk_ids = shift_teacher.topk(k, dim=-1)
        student_vals = shift_student.gather(-1, topk_ids)
        teacher_log_probs = F.log_softmax(topk_vals, dim=-1)
        student_log_probs = F.log_softmax(student_vals, dim=-1)
    else:
        teacher_log_probs = F.log_softmax(shift_teacher, dim=-1)
        student_log_probs = F.log_softmax(shift_student, dim=-1)

    if mode == "reverse":
        p_ref = teacher_log_probs.exp()
        return (p_ref * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    p_ref = student_log_probs.exp()
    return (p_ref * (student_log_probs - teacher_log_probs)).sum(dim=-1)

def build_full_conversation(record: dict, prompt_template: str, gt_answer: str, image: Image.Image = None) -> list[dict]:
    user_msg = build_messages(record, prompt_template, image)[0]
    if not gt_answer:
        return [user_msg,
                {"role": "assistant",
                 "content": [{"type": "text", "text": ""}]}]
    assistant_text = format_assistant_response(gt_answer)
    return [user_msg,
            {"role": "assistant",
             "content": [{"type": "text", "text": assistant_text}]}]

def opd_step(teacher, student, teacher_proc, processor, batch: list[dict],
             prompt_template: str, cfg: OPDCfg):
    from qwen_vl_utils import process_vision_info

    student_device = next(student.parameters()).device
    teacher_device = next(teacher.parameters()).device

    if len(batch) != 1:
        raise RuntimeError(
            f"opd_step requires batch_size=1 (got {len(batch)}). See "
            f"opd_step docstring for the Qwen3-VL processor batch-expansion "
            f"bug. Increase --grad-accum to compensate."
        )

    record = batch[0]
    pdf_path = record["pdf_file"]
    page_num = record["page"]
    
    try:
        student_img = render_pdf_page(pdf_path, page_num, dpi=cfg.student_render_dpi)
        teacher_img = render_pdf_page(pdf_path, page_num, dpi=cfg.teacher_render_dpi)
    except Exception as e:
        print(f"[data ] WARNING: failed to render PDF {pdf_path} page {page_num}: {e} — skipping",
              flush=True)
        return None

    student_messages_list = [build_messages(record, prompt_template, student_img)]
    student_flat = sum(student_messages_list, [])
    student_texts = [
        processor.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in student_messages_list
    ]
    student_image_inputs, _ = process_vision_info(student_flat)
    if student_image_inputs and not isinstance(student_image_inputs, list):
        student_image_inputs = [student_image_inputs]

    student_inputs = processor(
        text=student_texts, images=student_image_inputs, return_tensors="pt",
    )
    if isinstance(student_inputs, tuple):
        text_part, image_part = student_inputs
        student_inputs = {**(text_part or {}), **(image_part or {})}
    student_inputs = {k: (v.to(student_device) if hasattr(v, "to") else v)
                      for k, v in student_inputs.items()}
    student_inputs["mm_token_type_ids"] = build_mm_token_type_ids(
        student_inputs["input_ids"], processor,
    )

    if "pixel_values" not in student_inputs or student_inputs["pixel_values"].numel() == 0:
        print("[data ] WARNING: opd_step got a batch with no pixel_values — skipping",
              flush=True)
        return None
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    student.eval()
    _student_for_gen = student.module if hasattr(student, "module") else student
    if cfg.student_sharded:
        full_params_ctx = FSDP.summon_full_params(student, writeback=False, rank0_only=False)
    else:
        from contextlib import nullcontext
        full_params_ctx = nullcontext()
    with torch.no_grad(), full_params_ctx:
        gen = _student_for_gen.generate(
            **student_inputs,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=cfg.sampling_temperature,
            top_p=1.0,
            pad_token_id=pad_id,
            use_cache=True,
        )
    full_ids = gen if isinstance(gen, torch.Tensor) else gen.sequences
    student_prompt_len = student_inputs["input_ids"].shape[1]
    student.train()
    generated_ids = full_ids[:, student_prompt_len:]
    G = generated_ids.shape[1]

    teacher_messages_list = [build_messages(record, prompt_template, teacher_img)]
    teacher_flat = sum(teacher_messages_list, [])
    teacher_texts = [
        teacher_proc.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in teacher_messages_list
    ]
    teacher_image_inputs, _ = process_vision_info(teacher_flat)
    if teacher_image_inputs and not isinstance(teacher_image_inputs, list):
        teacher_image_inputs = [teacher_image_inputs]

    teacher_prompt_inputs = teacher_proc(
        text=teacher_texts, images=teacher_image_inputs, return_tensors="pt",
    )
    if isinstance(teacher_prompt_inputs, tuple):
        text_part, image_part = teacher_prompt_inputs
        teacher_prompt_inputs = {**(text_part or {}), **(image_part or {})}
    teacher_prompt_inputs = {
        k: (v.to(teacher_device) if hasattr(v, "to") else v)
        for k, v in teacher_prompt_inputs.items()
    }
    teacher_prompt_ids = teacher_prompt_inputs["input_ids"]
    teacher_prompt_len = teacher_prompt_ids.shape[1]

    teacher_full_ids = torch.cat([teacher_prompt_ids, generated_ids.to(teacher_device)], dim=1)
    teacher_prompt_attn = teacher_prompt_inputs["attention_mask"]
    teacher_gen_attn = torch.ones(
        (teacher_full_ids.shape[0], G), dtype=teacher_prompt_attn.dtype,
        device=teacher_device,
    )
    teacher_attn = torch.cat([teacher_prompt_attn, teacher_gen_attn], dim=1)

    teacher_kwargs = {
        "input_ids": teacher_full_ids,
        "attention_mask": teacher_attn,
        "pixel_values": teacher_prompt_inputs["pixel_values"],
        "image_grid_thw": teacher_prompt_inputs["image_grid_thw"],
        "mm_token_type_ids": build_mm_token_type_ids(teacher_full_ids, teacher_proc),
    }

    with torch.no_grad():
        teacher_out = teacher(**teacher_kwargs, use_cache=False)
    teacher_logits = teacher_out.logits.to(student_device)
    del teacher_out, teacher_kwargs, teacher_prompt_inputs
    if teacher_device != student_device:
        torch.cuda.empty_cache()

    student_inputs_full = dict(student_inputs)
    student_inputs_full["input_ids"] = full_ids
    student_inputs_full["attention_mask"] = (
        torch.ones_like(full_ids) if G > 0
        else student_inputs["attention_mask"]
    )
    student_inputs_full["mm_token_type_ids"] = build_mm_token_type_ids(
        full_ids, processor,
    )
    student_out = student(**student_inputs_full)
    student_logits = student_out.logits
    del student_out

    teacher_text = teacher_logits[:, teacher_prompt_len - 1 : teacher_prompt_len - 1 + G, :]
    student_text = student_logits[:, student_prompt_len - 1 : student_prompt_len - 1 + G, :]

    if cfg.kl_temperature != 1.0:
        T = cfg.kl_temperature
        teacher_text = teacher_text / T
        student_text = student_text / T

    kl = token_kl(teacher_text, student_text, cfg.kl_mode, k=cfg.kl_topk)
    kl_loss = kl.mean() if kl.numel() > 0 else torch.zeros((), device=student_device)

    nll_loss: torch.Tensor
    gt_answers = [record.get("gt_answer", "")]
    full_messages_list = [
        build_full_conversation(record, prompt_template, gt_answers[0], student_img)
    ]
    full_flat = sum(full_messages_list, [])
    full_texts = [
        processor.tokenizer.apply_chat_template(m, tokenize=False)
        for m in full_messages_list
    ]
    full_image_inputs, _ = process_vision_info(full_flat)
    if full_image_inputs and not isinstance(full_image_inputs, list):
        full_image_inputs = [full_image_inputs]

    full_inputs = processor(
        text=full_texts, images=full_image_inputs,
        return_tensors="pt",
    )
    if isinstance(full_inputs, tuple):
        text_part, image_part = full_inputs
        full_inputs = {**(text_part or {}), **(image_part or {})}
    full_inputs = {k: (v.to(student_device) if hasattr(v, "to") else v)
                   for k, v in full_inputs.items()}
    full_inputs["mm_token_type_ids"] = build_mm_token_type_ids(
        full_inputs["input_ids"], processor,
    )

    nll_grad_ctx = torch.no_grad() if cfg.sft_alpha == 0 else _nullcontext()
    with nll_grad_ctx:
        nll_out = student(**full_inputs)
        nll_logits = nll_out.logits.float()

        labels = full_inputs["input_ids"].clone()
        labels[labels == pad_id] = -100
        for tid in cfg.image_token_ids:
            labels[labels == tid] = -100

        prompt_only_msgs = [build_messages(record, prompt_template, student_img)]
        prompt_only_texts = [
            processor.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in prompt_only_msgs
        ]
        prompt_only = processor(
            text=prompt_only_texts, images=full_image_inputs,
            return_tensors="pt",
        )
        if isinstance(prompt_only, tuple):
            text_part, image_part = prompt_only
            prompt_only = {**(text_part or {}), **(image_part or {})}
        prompt_lens = prompt_only["attention_mask"].sum(dim=1)

        for i, gl in enumerate(gt_answers):
            if not gl:
                labels[i, :] = -100
                continue
            labels[i, : prompt_lens[i].item()] = -100

        shift_logits = nll_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        nll_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100, reduction="mean",
        )

    if cfg.sft_alpha > 0:
        nll_for_total = nll_loss
    else:
        nll_for_total = nll_loss.detach()
    total = (1.0 - cfg.sft_alpha) * kl_loss + cfg.sft_alpha * nll_for_total

    return total, kl_loss.detach(), nll_loss.detach()

def maybe_save(student, processor, output_dir: Path, step: int, every: int):
    if every <= 0 or step == 0 or step % every != 0:
        return
    ckpt = output_dir / f"step_{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(ckpt)
    processor.save_pretrained(ckpt)
    print(f"[ckpt] saved -> {ckpt}", flush=True)

def train(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    sharded = bool(args.student_shard) and world_size > 1
    distributed = bool(args.distributed) and world_size > 1
    assert not (sharded and distributed), (
        "--student-shard and --distributed are mutually exclusive; pick one.")

    if distributed or sharded:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        if args.student_gpus:
            gpu_ids = [int(x) for x in args.student_gpus.split(",") if x.strip() != ""]
            assert len(gpu_ids) == world_size, (
                f"--student-gpus has {len(gpu_ids)} ids but WORLD_SIZE={world_size}; "
                f"counts must match")
            actual_dev_id = gpu_ids[local_rank]
        else:
            actual_dev_id = local_rank
        torch.cuda.set_device(actual_dev_id)
        torch.distributed.init_process_group(backend="nccl")
        args.student_device = f"cuda:{actual_dev_id}"
        is_rank0 = (rank == 0)
    else:
        is_rank0 = True
        actual_dev_id = int(args.student_device.split(":")[1]) \
            if args.student_device.startswith("cuda:") else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.tb_dir:
        args.tb_dir = str(out_dir / "tb")
    elif not os.path.isabs(args.tb_dir):
        args.tb_dir = str(out_dir / args.tb_dir)

    teacher_device = f"cuda:{actual_dev_id}" if actual_dev_id is not None else args.teacher_device
    if is_rank0:
        mode_tag = "fsdp" if sharded else ("ddp" if distributed else "single")
        print(f"[{mode_tag:5s}] world_size={world_size} "
              f"student_device={args.student_device} teacher_device={teacher_device}",
              flush=True)
        print(f"[model] loading teacher {args.teacher_model} on {teacher_device} "
              f"(attn={args.attn_impl})", flush=True)
    teacher, teacher_proc = load_model(args.teacher_model, teacher_device,
                                       args.dtype, args.attn_impl)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    if is_rank0:
        print(f"[model] loading student {args.student_model} on {args.student_device} "
              f"(attn={args.attn_impl})", flush=True)
    student, processor = load_model(args.student_model, args.student_device,
                                     args.dtype, args.attn_impl)
    student.train()

    if args.grad_ckpt:
        _underlying = student.module if hasattr(student, "module") else student
        if hasattr(_underlying, "gradient_checkpointing_enable"):
            _underlying.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(_underlying, "enable_input_require_grads"):
                _underlying.enable_input_require_grads()
            if is_rank0:
                print("[grad ] gradient checkpointing enabled (use_reentrant=False)",
                      flush=True)
        else:
            if is_rank0:
                print("[grad ] WARNING: --grad-ckpt set but student model does not "
                      "support gradient_checkpointing_enable(); ignoring",
                      flush=True)

    if distributed:
        student = torch.nn.parallel.DistributedDataParallel(
            student, device_ids=[actual_dev_id], output_device=actual_dev_id,
            find_unused_parameters=False,
        )
    elif sharded:
        assert _HAS_FSDP, (
            "FSDP requested via --student-shard but torch.distributed.fsdp "
            "is not importable in this environment (torch>=2.0 required).")
        layer_cls = _find_decoder_layer_class(student)
        if layer_cls is not None:
            from functools import partial
            from torch.distributed.fsdp.wrap import (
                transformer_auto_wrap_policy as _taw,
            )
            wrap_policy = partial(_taw, transformer_layer_cls={layer_cls})
        else:
            from functools import partial
            from torch.distributed.fsdp.wrap import (
                size_based_auto_wrap_policy as _sbw,
            )
            wrap_policy = partial(_sbw, min_num_params=1e8)
        mp = MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        ) if MixedPrecision is not None else None
        student = FSDP(
            student,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp,
            device_id=actual_dev_id,
            use_orig_params=True,
            limit_all_gathers=True,
        )

    if teacher_proc.tokenizer.get_vocab() != processor.tokenizer.get_vocab():
        if is_rank0:
            print("[warn] teacher/student tokenizers differ; KL on token IDs may be invalid.",
                  flush=True)

    image_token_ids = tuple(sorted(gather_image_token_ids(processor)))
    if is_rank0:
        print(f"[mask ] image token ids: {image_token_ids}", flush=True)

    tb_writer = None
    if is_rank0 and args.tb_dir:
        tb_path = os.path.join(args.tb_dir, "tb")
        os.makedirs(tb_path, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=tb_path)
        print(f"[tb   ] tensorboard logs -> {tb_path}", flush=True)

    train_log_fp = None
    if is_rank0 and not args.no_train_log_jsonl:
        train_log_path = os.path.join(out_dir, "train_log.jsonl")
        train_log_fp = open(train_log_path, "a", encoding="utf-8")
        print(f"[log  ] per-step JSONL metrics -> {train_log_path}", flush=True)

    def _close_train_log():
        if train_log_fp is not None:
            try:
                train_log_fp.flush()
                train_log_fp.close()
            except Exception:
                pass

    cfg = OPDCfg(max_new_tokens=args.max_new_tokens,
                 sampling_temperature=args.sampling_temperature,
                 kl_temperature=args.kl_temperature,
                 grad_clip=args.grad_clip,
                 image_token_ids=image_token_ids,
                 kl_mode=args.kl_mode,
                 sft_alpha=args.sft_alpha,
                 kl_topk=args.kl_topk,
                 teacher_render_dpi=args.teacher_render_dpi,
                 student_render_dpi=args.student_render_dpi,
                 student_sharded=sharded)

    dataset = ManifestDataset(args.manifest, max_samples=args.max_samples)
    if is_rank0:
        print(f"[data ] {len(dataset)} samples from {args.manifest}", flush=True)

    if distributed:
        from torch.utils.data import DistributedSampler
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                            collate_fn=identity_collate,
                            num_workers=args.num_workers, drop_last=True)
    else:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            collate_fn=identity_collate,
                            num_workers=args.num_workers, drop_last=True)

    optim = torch.optim.AdamW(student.parameters(), lr=args.lr,
                              betas=(0.9, 0.95), weight_decay=args.weight_decay)

    global_step = 0
    optim.zero_grad()
    t_start = time.time()
    log_loss = 0.0
    log_kl = 0.0
    log_nll = 0.0
    log_n = 0

    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        if distributed:
            sampler.set_epoch(epoch)
        for batch in loader:
            try:
                out = opd_step(teacher, student, teacher_proc, processor,
                               batch, args.prompt_template, cfg)
            except torch.cuda.OutOfMemoryError as oom_err:
                if is_rank0:
                    try:
                        n_dev = torch.cuda.device_count()
                        lines = []
                        for i in range(n_dev):
                            free_b, total_b = torch.cuda.mem_get_info(i)
                            alloc_b = torch.cuda.memory_allocated(i)
                            res_b = torch.cuda.memory_reserved(i)
                            lines.append(
                                f"cuda:{i} free={free_b/1e9:.1f}G "
                                f"alloc={alloc_b/1e9:.1f}G "
                                f"reserved={res_b/1e9:.1f}G "
                                f"total={total_b/1e9:.1f}G"
                            )
                        print(f"[oom] {oom_err}; " + " | ".join(lines), flush=True)
                    except Exception:
                        print(f"[oom] {oom_err}", flush=True)
                torch.cuda.empty_cache()
                if cfg.student_sharded:
                    try:
                        from torch.distributed.fsdp.fully_sharded_data_parallel import TrainingState as _TS
                        from torch.distributed.fsdp._common_utils import HandleTrainingState as _HTS
                        if student.training_state == _TS.FORWARD_BACKWARD:
                            student.training_state = _TS.IDLE
                            if student._handle is not None:
                                student._handle._training_state = _HTS.IDLE
                    except Exception as reset_err:
                        if is_rank0:
                            print(f"[oom] FSDP state reset failed: {reset_err}",
                                  flush=True)
                if is_rank0:
                    print("[oom] skipping batch (lower --max-new-tokens / "
                          "--teacher-render-dpi / --student-render-dpi, "
                          "add --grad-ckpt, or lower --batch-size)",
                          flush=True)
                continue
            if out is None:
                continue
            loss, kl_val, nll_val = out
            (loss / args.grad_accum).backward()
            log_loss += loss.item()
            log_kl += kl_val.item()
            log_nll += nll_val.item()
            log_n += 1
            global_step += 1

            if global_step % args.grad_accum == 0:
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
                optim.step()
                optim.zero_grad()

            if is_rank0 and global_step % args.log_steps == 0:
                avg_loss = log_loss / max(log_n, 1)
                avg_kl = log_kl / max(log_n, 1)
                avg_nll = log_nll / max(log_n, 1)
                elapsed = time.time() - t_start
                qps = global_step / elapsed if elapsed > 0 else 0.0
                mem_gb = torch.cuda.max_memory_allocated(args.student_device) / 1e9
                msg = f"[step {global_step:>6d}] loss={avg_loss:.4f}  kl={avg_kl:.4f}  nll={avg_nll:.4f}  qps={qps:.2f}  peak_mem={mem_gb:.1f}G"
                print(msg, flush=True)
                if train_log_fp is not None:
                    import json as _json
                    import datetime as _dt
                    try:
                        cur_lr = optim.param_groups[0]["lr"]
                    except Exception:
                        cur_lr = float(args.lr)
                    if cfg.sft_alpha > 0 and avg_nll is not None and avg_nll > 0:
                        try:
                            kl_nll_ratio = (
                                (1.0 - cfg.sft_alpha) * avg_kl
                                / max(cfg.sft_alpha * avg_nll, 1e-9)
                            )
                        except Exception:
                            kl_nll_ratio = None
                    else:
                        kl_nll_ratio = None
                    record = {
                        "step": int(global_step),
                        "loss": float(avg_loss),
                        "kl": float(avg_kl),
                        "nll": float(avg_nll),
                        "sft_alpha": float(cfg.sft_alpha),
                        "kl_vs_nll_ratio": kl_nll_ratio,
                        "qps": float(qps),
                        "peak_mem_gb": float(mem_gb),
                        "lr": float(cur_lr),
                        "timestamp": _dt.datetime.utcnow().isoformat() + "Z",
                    }
                    train_log_fp.write(_json.dumps(record, ensure_ascii=False) + "\n")
                    train_log_fp.flush()
                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", avg_loss, global_step)
                    tb_writer.add_scalar("train/kl", avg_kl, global_step)
                    tb_writer.add_scalar("train/nll", avg_nll, global_step)
                    if cfg.sft_alpha > 0 and avg_nll > 0:
                        tb_writer.add_scalar(
                            "train/kl_vs_nll_ratio",
                            (1.0 - cfg.sft_alpha) * avg_kl
                            / max(cfg.sft_alpha * avg_nll, 1e-9),
                            global_step,
                        )
                    tb_writer.add_scalar("train/learning_rate",
                                         optim.param_groups[0]["lr"], global_step)
                    tb_writer.add_scalar("train/peak_mem_gb", mem_gb, global_step)
                    tb_writer.add_scalar("train/qps", qps, global_step)
                log_loss, log_kl, log_nll, log_n = 0.0, 0.0, 0.0, 0

            if is_rank0:
                maybe_save(student.module if (distributed or sharded) else student,
                           processor, out_dir, global_step, args.save_steps)

            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break

    if is_rank0:
        student_to_save = student.module if (distributed or sharded) else student
        student_to_save.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)
        print(f"\n[done] final weights saved to {out_dir}", flush=True)

    if tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()

    _close_train_log()

    if distributed:
        torch.distributed.destroy_process_group()
    return 0

def parse_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[s]

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=False, default=None,
                        help="glob pattern for OCR JSONL files with pdf_file/page/text")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Cap on usable records kept after filtering. "
                             "0 (default) = no cap; e.g. 64 for a quick smoke run. "
                             "The cap is on records that pass the PDF/text checks, "
                             "not on JSONL lines read — bad records are still filtered "
                             "and reported in the [data] banner.")
    parser.add_argument("--teacher-model", required=False, default=None)
    parser.add_argument("--student-model", required=False, default=None)
    parser.add_argument("--output-dir", required=False, default=None)

    parser.add_argument("--teacher-device", default="cuda:0",
                        help="Teacher device. In single-GPU mode, the teacher is "
                             "loaded onto this device. In DDP/FSDP mode (torchrun), "
                             "this value is ignored — each rank pins the teacher to "
                             "its own local GPU (the same device as its student shard).")
    parser.add_argument("--student-device", default="cuda:1",
                        help="Student device. In single-GPU mode, the student is "
                             "loaded onto this device. In DDP/FSDP mode, this value "
                             "is overridden by the rank's local GPU.")
    parser.add_argument("--teacher-render-dpi", type=int, default=100,
                        help="DPI used to render each PDF page for the teacher model. "
                             "Default 100 — teacher 'sees more' than the student.")
    parser.add_argument("--student-render-dpi", type=int, default=40,
                        help="DPI used to render each PDF page for the student model. "
                             "Default 40 — student is the low-resolution model.")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn-impl", default="flash_attention_2",
                        choices=["flash_attention_2", "sdpa", "eager"],
                        help="HF attention implementation for both teacher and student. "
                             "Default flash_attention_2 falls back to sdpa if FA2 is "
                             "unavailable in the env.")
    parser.add_argument("--grad-ckpt", action="store_true",
                        help="Enable gradient checkpointing on the student. Trades a "
                             "~30%% step-time increase for a large drop in activation "
                             "memory (roughly 4-8GB on a 4B VLM at 2048-token prompts). "
                             "Recommended whenever the student is FSDP-sharded, and "
                             "strongly recommended on 40GB-or-less GPUs.")

    parser.add_argument("--distributed", action="store_true",
                        help="Enable DDP for multi-GPU student training. Launch with "
                             "`torchrun --nproc_per_node=N ...`. Each rank gets one "
                             "GPU from --student-gpus (or LOCAL_RANK if unset). "
                             "Student is replicated per rank (DDP only shards "
                             "gradients, not params). Teacher is loaded onto each "
                             "rank's own local GPU (one copy per rank).")
    parser.add_argument("--student-gpus", type=str, default="",
                        help="Comma-separated GPU ids for DDP/FSDP ranks, e.g. "
                             "'0,1' for a 2-GPU box. Rank i uses the i-th id. "
                             "Length must equal torchrun's --nproc_per_node. "
                             "Each rank's teacher lives on its own local GPU "
                             "(same device as its student shard).")
    parser.add_argument("--student-shard", action="store_true",
                        help="Enable FSDP for the student model. Parameters, "
                             "gradients and optimizer state are sharded across "
                             "the --student-gpus ranks (FULL_SHARD) so per-GPU "
                             "memory is ~1/world_size of the full model. Use "
                             "this when the student doesn't fit on a single "
                             "GPU. Mutually exclusive with --distributed. "
                             "Launch with `torchrun --nproc_per_node=N`.")

    parser.add_argument("--prompt-template", default=DEFAULT_OCR_PROMPT,
                        help="user-side prompt template for OCR task")

    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--sampling-temperature", type=float, default=1.0,
                        help="student sampling temperature (1.0 = on-policy)")
    parser.add_argument("--kl-temperature", type=float, default=1.0,
                        help="temperature on logits before KL; 1.0 = no softening")
    parser.add_argument("--kl-mode", choices=["reverse", "forward"], default="reverse",
                        help="reverse = KL(P_T||P_S) mode-seeking (default); "
                             "forward = KL(P_S||P_T) mode-covering")
    parser.add_argument("--kl-topk", type=int, default=0,
                        help="if >0, use sparse selective KL over teacher's top-K tokens "
                             "only (MiniLLM-style); 0 = full vocab KL (default). "
                             "Big memory win: avoids fp32 [B, L, V] softmax tensors.")
    parser.add_argument("--sft-alpha", type=float, default=0.0,
                        help="weight of GT NLL loss in total loss. The NLL "
                             "scalar is computed and logged on every step "
                             "regardless of this value; setting it to 0 just "
                             "stops the gradient from flowing through NLL "
                             "(it becomes a pure monitor metric, not a "
                             "loss term). 0 = pure OPD. Because the "
                             "labelled data we currently train on does not "
                             "always include a `gt_answer` field, the "
                             "default is 0 (pure OPD + NLL-as-monitor). "
                             "Override to 0.10-0.20 to mix NLL into the "
                             "loss when `gt_answer` is actually populated.")
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="if >0, stop after this many optimizer steps (debug)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=0,
                        help="0 = only final save")
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument(
        "--no-train-log-jsonl", action="store_true",
        help="Skip writing the per-step metrics to "
             "<output-dir>/train_log.jsonl. Useful for tiny smoke runs "
             "that don't need an analytics trail.",
    )
    parser.add_argument("--tb-dir", default="",
                        help="TensorBoard log directory (relative paths "
                             "are interpreted against --output-dir). Empty = disabled.")
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/distill_local.yaml')
    require_paths(args, ['manifest', 'teacher_model', 'student_model', 'output_dir'])
    if not torch.cuda.is_available():
        print("[error] CUDA required (this script runs teacher + student in parallel).",
              file=sys.stderr)
        return 1

    args.dtype = parse_dtype(args.dtype)
    return train(args)

if __name__ == "__main__":
    sys.exit(main())
