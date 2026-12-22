
from __future__ import annotations

import argparse
import atexit
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cofe.config import add_config_args, parse_with_config, require_paths


from cofe.patching import install_user_files, restore_upstream
_QWENVL_PATCH_DIR = install_user_files()

def _restore_qwenvl_upstream() -> None:
    if os.environ.get("QWENVL_KEEP_MODIFIED") == "1":
        return
    try:
        target = _QWENVL_PATCH_DIR
        backup_dir = PROJECT_ROOT / (
            f".hf_qwen3vl_backup_"
            f"{hashlib.md5(str(target).encode()).hexdigest()[:8]}"
        )
        if not backup_dir.exists():
            return
        for fname in ("modeling_qwen3_vl.py", "processing_qwen3_vl.py",
                      "configuration_qwen3_vl.py"):
            backup = backup_dir / fname
            if backup.exists():
                shutil.copy2(backup, target / fname)
        pycache = target / "__pycache__"
        if pycache.exists():
            shutil.rmtree(pycache)
        importlib.invalidate_caches()
        for m in list(sys.modules):
            if "qwen3_vl" in m:
                del sys.modules[m]
        print(f"[finetune] restored upstream qwen3_vl files in {target}")
    except Exception as e:
        print(f"[finetune] WARN: failed to restore upstream qwen3_vl: "
              f"{type(e).__name__}: {e!r}")

atexit.register(_restore_qwenvl_upstream)

import torch
from transformers import TrainingArguments

from cofe.common import (
    DualBranchSample,
    DualBranchTrainer,
    DualBranchVLDataset,
    detect_data_format,
    dual_branch_collate,
    freeze_for_llm_only,
    load_jsonl,
    load_model_and_processor,
    load_parquet_samples,
    training_args_kwargs,
)

def _is_self_ask_jsonl(path: str) -> bool:
    import json as _json
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw or raw.startswith("#"):
                    continue
                row = _json.loads(raw)
                break
            else:
                return False
    except (OSError, _json.JSONDecodeError):
        return False
    msgs = row.get("messages")
    return (
        isinstance(row.get("image_path"), str)
        and isinstance(msgs, list)
        and len(msgs) >= 2
        and any(m.get("role") == "assistant" for m in msgs)
    )

def _load_jsonl_dispatch(path: str) -> list[DualBranchSample]:
    if _is_self_ask_jsonl(path):
        return _load_self_ask_jsonl(path)
    return load_jsonl(path)

def _load_self_ask_jsonl(path: str) -> list[DualBranchSample]:
    import json as _json

    samples: list[DualBranchSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            try:
                row = _json.loads(raw)
            except _json.JSONDecodeError as e:
                print(
                    f"[finetune] WARN: skipping {path}:{line_no} — bad JSON "
                    f"({e})"
                )
                continue

            image_path = row.get("image_path")
            messages = row.get("messages")
            if not image_path or not isinstance(messages, list):
                print(
                    f"[finetune] WARN: skipping {path}:{line_no} — "
                    "missing image_path or messages"
                )
                continue

            response_text: str | None = None
            trimmed_messages: list[dict] = []
            for m in messages:
                if m.get("role") == "assistant":
                    c = m.get("content")
                    response_text = c if isinstance(c, str) else _json.dumps(c)
                else:
                    trimmed_messages.append(m)
            if response_text is None:
                print(
                    f"[finetune] WARN: skipping {path}:{line_no} — "
                    "no assistant turn"
                )
                continue

            samples.append(
                DualBranchSample(
                    image_path=image_path,
                    messages=trimmed_messages,
                    response=response_text,
                )
            )
    print(
        f"[finetune] loaded {len(samples)} self-ask samples from {path}"
    )
    return samples

class FinetuningTrainer(DualBranchTrainer):

    def __init__(
        self,
        *args,
        teacher_api: TeacherAPIClient | None = None,
        kl_weight: float = 0.5,
        kl_temperature: float = 2.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.teacher_api = teacher_api
        self.kl_weight = kl_weight
        self.kl_temperature = kl_temperature
        self.teacher_model = None

    def _remote_kl(
        self,
        student_logits: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        answer_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.teacher_api is None:
            return torch.zeros((), device=student_logits.device)

        device = student_logits.device
        vocab = student_logits.size(-1)

        s_logits = student_logits[..., :-1, :]
        s_labels = labels[..., 1:]
        s_mask = answer_mask[..., 1:].bool()
        s_ids = input_ids

        T = float(self.kl_temperature)
        log_student = F.log_softmax(s_logits / T, dim=-1)

        per_sample_kls: list[torch.Tensor] = []

        cfg = self.teacher_api.cfg
        floor_log = float(torch.log(torch.tensor(cfg.logprob_floor)))

        for b in range(s_logits.size(0)):
            ans_mask = s_mask[b]
            n_ans = int(ans_mask.sum().item())
            if n_ans == 0:
                continue
            ans_label_ids = s_labels[b][ans_mask].tolist()
            ans_input_ids = s_ids[b][ans_mask].tolist()
            if not ans_label_ids:
                continue

            meta = self._sample_meta.get(b) if hasattr(self, "_sample_meta") else None
            if meta is None:
                tok = getattr(self, "tokenizer", None) or getattr(
                    self, "processing_class", None
                )
                try:
                    response_text = tok.decode(ans_label_ids) if tok else ""
                    question_text = response_text or "answer:"
                except Exception:
                    response_text, question_text = "", "answer:"
                image_paths = []
            else:
                question_text = meta.get("question_text", "")
                response_text = meta.get("response_text", "")
                image_paths = meta.get("image_paths", []) or []

            teacher_logprobs = self.teacher_api.get_teacher_logprobs(
                question_text=question_text,
                image_paths=image_paths,
                response_text=response_text,
            )
            if not teacher_logprobs:
                continue

            n = min(len(teacher_logprobs), len(ans_input_ids))
            if n == 0:
                continue
            teacher_logprob = teacher_logprobs[:n]
            ans_label_ids = ans_label_ids[:n]
            ans_input_ids = ans_input_ids[:n]

            t_log_full = torch.full((n, vocab), floor_log, device=device)
            t_log_full[torch.arange(n, device=device),
                       torch.tensor(ans_input_ids, device=device)] = torch.tensor(
                teacher_logprob, device=device
            )
            t_log_full = t_log_full - torch.logsumexp(t_log_full, dim=-1, keepdim=True)
            t_prob = torch.exp(t_log_full)

            s_log_b = log_student[b, :n, :]
            kl = F.kl_div(s_log_b, t_prob, reduction="none").sum(dim=-1)

            per_sample_kls.append(kl)
            per_sample_counts.append(n)

        if not per_sample_kls:
            return torch.zeros((), device=device)

        all_kl = torch.cat(per_sample_kls, dim=0)
        kl_mean = all_kl.mean()
        return kl_mean * (T ** 2)

    def compute_loss(
        self,
        model,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        answer_mask = inputs.pop("answer_mask", None)
        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")

        outputs = model(**inputs)
        lm_loss = outputs.loss

        kl_value = torch.zeros((), device=lm_loss.device)
        if (
            self.teacher_api is not None
            and self.kl_weight > 0
            and answer_mask is not None
            and labels is not None
            and input_ids is not None
        ):
            kl_value = self._remote_kl(
                student_logits=outputs.logits,
                input_ids=input_ids,
                labels=labels,
                answer_mask=answer_mask,
            )

        w = self.loss_weights
        total = w["lm"] * lm_loss + self.kl_weight * kl_value

        return (total, outputs) if return_outputs else total

def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 (finetuning): full-param SFT with KL distillation."
    )
    parser.add_argument(
        "--student_init", required=False,
        default=None,
        help="Path to the v2-warmup checkpoint directory "
             "(`<output_dir of warmup_v2.py>/final`). This is a "
             "`merge_and_unload`ed Qwen3-VL that includes the trained "
             "dual-branch new modules (`query_extractor`, "
             "`low_res_merger`, `lo_out_norm`, "
             "`deepstack_query_extractors`, "
             "`deepstack_low_res_merger_list`) — it is the **only** "
             "model loaded on-device. The teacher is an HTTP API and "
             "needs no local copy.",
    )
    parser.add_argument(
        "--data_path", required=False, nargs="+", default=None,
        help="One or more paths to training data. Each entry may be: "
             "(a) a single .jsonl file, (b) a single .parquet file, "
             "(c) a glob pattern (e.g. /.../train-*.parquet), or "
             "(d) a directory containing *.parquet / *.jsonl. "
             "Format is auto-detected per entry; mixing jsonl and parquet "
             "entries is supported."
    )
    parser.add_argument("--output_dir", required=False, default=None)
    parser.add_argument(
        "--image_cache_dir", default=None,
        help="Where to materialise embedded parquet image bytes as PNGs "
             "(content-addressed, sha256). Defaults to "
             "<output_dir>/_image_cache when unset."
    )
    parser.add_argument(
        "--docvqa_instruction", default=None,
        help="Override the default DocVQA instruction. The default "
             "asks the model to answer with short verbatim spans from "
             "the document (matches the official DocVQA evaluator)."
    )
    parser.add_argument(
        "--no_expand_per_answer", action="store_true",
        help="Disable per-answer sample expansion: every parquet (Q, A[]) "
             "row produces a single sample whose response is the answers "
             "joined by ' / '. Default: emit one sample per accepted answer."
    )
    parser.add_argument(
        "--max_train_samples", type=int, default=None,
        help="Optional cap on the number of training samples (after answer "
             "expansion). Useful for smoke runs."
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="LR for the LLM. The visual modules and the "
                             "warmup-introduced new modules "
                             "(query_extractor, low_res_merger) are frozen "
                             "in this phase, so only this single LR is used.")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument(
        "--skip_save", action="store_true",
        help="If set, skip the model checkpoint and processor save at "
             "<output_dir>/final. By default (no flag), training saves "
             "the model after training finishes.",
    )
    parser.add_argument("--kl_weight", type=float, default=0.0,
                        help="Weight of the KL distillation term (kept for "
                             "backwards compatibility). Default 0.0 means "
                             "the trainer runs **pure SFT** on the response "
                             "produced by the teacher — no KL, no remote "
                             "calls. Set >0 only if you want to mix in KL "
                             "against the API teacher; you will also need "
                             "to clear `--disable_teacher`.")
    parser.add_argument("--kl_temperature", type=float, default=2.0)
    parser.add_argument("--disable_kl", action="store_true",
                        help="Skip KL distillation (use only LM + aux). "
                             "Redundant now that --kl_weight defaults to "
                             "0, but kept for backwards compatibility.")
    parser.add_argument("--disable_teacher", action="store_true",
                        help="Don't load a teacher at all (use only LM + aux). "
                             "With the API teacher this short-circuits the "
                             "remote calls; the trainer degrades to plain LM.")
    parser.add_argument(
        "--teacher_api_base", default=None,
        help="Base URL of the OpenAI-compatible teacher endpoint.",
    )
    parser.add_argument(
        "--teacher_api_model", default=None,
        help="Model name the teacher endpoint serves.",
    )
    parser.add_argument(
        "--teacher_api_key", default=None,
        help="Bearer token for the teacher endpoint. Falls back to the "
             "OPENAI_API_KEY env var when unset.",
    )
    parser.add_argument(
        "--teacher_max_inflight", type=int, default=4,
        help="Maximum concurrent teacher API requests.",
    )
    parser.add_argument(
        "--teacher_timeout_s", type=float, default=60.0,
        help="Per-request HTTP timeout for the teacher API.",
    )
    parser.add_argument(
        "--teacher_top_logprobs_k", type=int, default=20,
        help="top_logprobs value sent to the teacher endpoint.",
    )
    parser.add_argument(
        "--teacher_logprob_floor", type=float, default=1e-6,
        help="Probability floor for tokens missing from the top-k logprobs.",
    )
    parser.add_argument(
        "--teacher_cache_dir", default=None,
        help="Disk cache directory for teacher logprobs. Defaults to "
             "<output_dir>/_teacher_logprob_cache.",
    )
    parser.add_argument(
        "--teacher_prefetch", action="store_true",
        help="At training start, issue all missing teacher API calls in "
             "parallel to warm the cache. Recommended for fast first epoch.",
    )
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/config.yaml', section="finetune")
    require_paths(args, ['student_init', 'data_path', 'output_dir'])
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    os.makedirs(args.output_dir, exist_ok=True)

    student_init_path = Path(args.student_init)
    if (student_init_path / "final").is_dir():
        student_init_path = student_init_path / "final"
    student_init_path = str(student_init_path)

    print(f"[finetune] Loading student from {student_init_path} ...")
    model, processor, _ = load_model_and_processor(
        student_init_path, dtype=dtype, device_map=args.device_map
    )

    counts = freeze_for_llm_only(model)
    print(
        f"[finetune] params after freeze: "
        f"trainable={counts['trainable']/1e6:.2f}M, "
        f"frozen={counts['frozen']/1e6:.2f}M"
    )

    teacher_api = None
    if (
        args.kl_weight > 0
        and not args.disable_teacher
        and not args.disable_kl
    ):
        from cofe.teacher_api import (
            TeacherAPIConfig,
            TeacherAPIClient,
            TeacherLogprobCache,
        )
        cache_dir = (
            args.teacher_cache_dir
            if args.teacher_cache_dir
            else os.path.join(args.output_dir, "_teacher_logprob_cache")
        )
        teacher_cfg = TeacherAPIConfig(
            base_url=args.teacher_api_base,
            model=args.teacher_api_model,
            api_key=args.teacher_api_key,
            timeout_s=args.teacher_timeout_s,
            max_inflight=args.teacher_max_inflight,
            top_logprobs_k=args.teacher_top_logprobs_k,
            logprob_floor=args.teacher_logprob_floor,
        )
        teacher_api = TeacherAPIClient(
            teacher_cfg,
            cache=TeacherLogprobCache(cache_dir),
        )
        print(
            f"[finetune] remote teacher ready: base={teacher_cfg.base_url}, "
            f"model={teacher_cfg.model}, cache={cache_dir}"
        )
    else:
        print(
            "[finetune] pure SFT — no remote teacher, KL term is zero."
        )

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        print("[finetune] gradient checkpointing enabled")

    lr = args.lr

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    print(
        f"[finetune] param groups: llm={trainable_count/1e6:.2f}M "
        f"(single lr={lr}, visual + new modules frozen)"
    )
    if trainable_count == 0:
        raise RuntimeError(
            "freeze_for_llm_only left zero trainable parameters. "
            "Check that the model exposes `model.language_model.*` / `lm_head`."
        )

    from torch.optim import AdamW
    optimizer = AdamW(
        trainable_params,
        lr=lr,
        weight_decay=args.weight_decay,
    )

    image_cache_dir = (
        args.image_cache_dir
        if args.image_cache_dir
        else os.path.join(args.output_dir, "_image_cache")
    )
    instruction = (
        args.docvqa_instruction
        if args.docvqa_instruction is not None
        else None
    )
    from cofe.common import DEFAULT_DOCVQA_INSTRUCTION as _DEFAULT_INSTR
    parquet_instruction = instruction if instruction is not None else _DEFAULT_INSTR

    samples = []
    for entry in args.data_path:
        fmt = detect_data_format(entry)
        if fmt == "jsonl":
            entry_samples = _load_jsonl_dispatch(entry)
        elif fmt == "parquet":
            entry_samples = load_parquet_samples(
                parquet_paths=[entry],
                cache_dir=image_cache_dir,
                instruction=parquet_instruction,
                expand_per_answer=(not args.no_expand_per_answer),
            )
        else:
            raise ValueError(f"Unknown data format {fmt!r} for {entry!r}")
        print(
            f"[finetune] {entry}: format={fmt}, loaded {len(entry_samples)} samples"
        )
        samples.extend(entry_samples)

    if args.max_train_samples is not None and len(samples) > args.max_train_samples:
        import random as _random
        _rng = _random.Random(0)
        samples = samples[: args.max_train_samples]
    print(f"[finetune] total samples: {len(samples)}")
    train_dataset = DualBranchVLDataset(
        samples=samples,
        processor=processor,
        max_length=args.max_length,
        verify_images=True,
        verify_sample_size=-1,
        drop_bad=True,
        dropped_log_path=os.path.join(args.output_dir, "dropped_samples.jsonl"),
    )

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
            bf16=(args.dtype == "bfloat16"),
            fp16=(args.dtype == "float16"),
            gradient_checkpointing=args.gradient_checkpointing,
            max_grad_norm=args.max_grad_norm,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            logging_steps=args.logging_steps,
            logging_dir=os.path.join(args.output_dir, "logs"),
            report_to=[],
            remove_unused_columns=False,
            dataloader_num_workers=2,
            ddp_find_unused_parameters=False,
            optim="adamw_torch",
        ),
    )

    trainer = FinetuningTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=dual_branch_collate,
        optimizers=(optimizer, None),
        loss_schedule="main_only",
        gate_warmup_steps=0,
        teacher_api=teacher_api,
        kl_weight=0.0 if args.disable_kl else args.kl_weight,
        kl_temperature=args.kl_temperature,
    )

    from transformers import TrainerCallback
    import json as _json_ft

    class _JsonlStepLog(TrainerCallback):
        def __init__(self, log_path: Path):
            self.log_path = Path(log_path)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.log_path, "a", buffering=1)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            entry = {"step": state.global_step, **logs}
            self._fh.write(_json_ft.dumps(entry) + "\n")

        def on_train_end(self, args, state, control, **kwargs):
            try:
                self._fh.close()
            except Exception:
                pass

    log_path_ft = Path(os.path.join(args.output_dir, "logs")) / "train.log"
    log_callback_ft = _JsonlStepLog(log_path_ft)
    trainer.add_callback(log_callback_ft)
    print(f"[finetune] step-log -> {log_path_ft}")

    if args.teacher_prefetch and args.kl_weight <= 0:
        print(
            "[finetune] --teacher_prefetch ignored: KL weight is 0 "
            "(pure SFT); no remote teacher needed."
        )
    if teacher_api is not None and args.teacher_prefetch and args.kl_weight > 0:
        from cofe.teacher_api import prefetch_teacher_logprobs

        def _extract_qa(sample):
            try:
                content = sample.messages[-1]["content"]
                txt_parts = [
                    p.get("text", "") for p in content if p.get("type") == "text"
                ]
                q = "\n".join(txt_parts).strip()
            except Exception:
                q = ""
            return q, [sample.image_path] if getattr(sample, "image_path", "") else [], sample.response

        prefetch_teacher_logprobs(
            teacher_api,
            items=train_dataset.samples,
            key_extractor=_extract_qa,
        )
        stats = teacher_api.stats()
        print(
            f"[finetune] prefetch done: ok={stats['ok']} fail={stats['fail']}"
        )

    print("[finetune] starting training ...")
    trainer.train()

    if args.skip_save:
        print("[finetune] --skip_save set, skipping model checkpoint and "
              "processor save. Training finished.")
    else:
        final_dir = os.path.join(args.output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)
        trainer.save_model(final_dir)
        processor.save_pretrained(final_dir)
        print(f"[finetune] done. Saved to {final_dir}")
        with open(os.path.join(final_dir, "finetune_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

if __name__ == "__main__":
    main()
