
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
)

def training_args_kwargs(**kwargs) -> dict:
    """Translate/filter ``TrainingArguments`` kwargs across transformers versions.

    transformers 5.x merged ``warmup_ratio`` into ``warmup_steps`` (a float
    in ``[0, 1)`` is interpreted as a ratio of total steps) and removed
    ``logging_dir``.  Unknown kwargs for the *installed* version are
    dropped so entry points stay runnable on both 4.x and 5.x.
    """
    import inspect

    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    out: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in params:
            out[key] = value
        elif key == "warmup_ratio" and "warmup_steps" in params:
            out["warmup_steps"] = value  # float in [0, 1) == ratio in 5.x
        # else: option removed by the installed transformers — drop silently
    return out


def load_model_and_processor(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict = "auto",
):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    if hasattr(processor, "update_from_vision_config"):
        processor.update_from_vision_config(config.vision_config)

    extra_kwargs: dict = {}

    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            torch_dtype=dtype,
            strict=False,
            low_cpu_mem_usage=True,
            device_map=device_map,
            trust_remote_code=True,
            **extra_kwargs,
        )
    except TypeError:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
            **extra_kwargs,
        )

    if (
        getattr(model.model.visual, "use_dual_branch", False)
        and hasattr(model.model.visual, "low_res_blocks")
    ):
        n_mirrored = 0
        src_blocks = model.model.visual.blocks
        dst_blocks = model.model.visual.low_res_blocks
        for src_block, dst_block in zip(src_blocks, dst_blocks):
            src_sd = src_block.state_dict()
            dst_sd = dst_block.state_dict()
            for k in dst_sd:
                if k in src_sd:
                    if dst_sd[k].shape != src_sd[k].shape:
                        raise RuntimeError(
                            f"shape mismatch on mirror: "
                            f"visual.blocks.{k} {src_sd[k].shape} vs "
                            f"visual.low_res_blocks.{k} {dst_sd[k].shape}"
                        )
                    dst_sd[k].copy_(src_sd[k])
                    n_mirrored += 1
        print(
            f"[load] mirrored {n_mirrored} param tensors from "
            f"visual.blocks.* → visual.low_res_blocks.*"
        )
    return model, processor, config

def init_low_res_merger_from_merger(model: torch.nn.Module) -> torch.nn.Module:
    hi_merger = model.model.visual.merger
    lo_merger = model.model.visual.low_res_merger

    def _base_linear(m):
        return m.base if hasattr(m, "base") else m

    hi_fc1 = _base_linear(hi_merger.linear_fc1)
    hi_fc2 = _base_linear(hi_merger.linear_fc2)
    lo_fc1 = _base_linear(lo_merger.linear_fc1)
    lo_fc2 = _base_linear(lo_merger.linear_fc2)

    fc1_in = hi_fc1.in_features
    lo_fc1_in = lo_fc1.in_features
    if lo_fc1_in % fc1_in != 0:
        print(
            f"[init] WARN: lo_merger fc1_in ({lo_fc1_in}) is not a "
            f"multiple of hi_merger fc1_in ({fc1_in}); skipping Kronecker "
            f"init (low-res merger stays random)."
        )
        return model

    n_blocks = lo_fc1_in // fc1_in

    with torch.no_grad():
        lo_fc1_w = torch.block_diag(
            *[hi_fc1.weight] * n_blocks
        )
        lo_fc1_b = hi_fc1.bias.repeat(n_blocks)
        lo_fc1.weight.copy_(lo_fc1_w)
        lo_fc1.bias.copy_(lo_fc1_b)

        lo_fc2_w = (
            torch.cat([hi_fc2.weight] * n_blocks, dim=1)
            / (n_blocks ** 0.5)
        )
        lo_fc2.weight.copy_(lo_fc2_w)
        lo_fc2.bias.copy_(hi_fc2.bias)

        print(
            f"[init] low_res_merger ← merger (Kronecker, "
            f"n_blocks={n_blocks}, fc1 scale=1, fc2 scale=1/sqrt({n_blocks}))"
        )

    if hasattr(model.model.visual, "deepstack_low_res_merger_list"):
        for i, ds_lo_merger in enumerate(
            model.model.visual.deepstack_low_res_merger_list
        ):
            ds_lo_fc1 = _base_linear(ds_lo_merger.linear_fc1)
            ds_lo_fc2 = _base_linear(ds_lo_merger.linear_fc2)
            with torch.no_grad():
                ds_lo_fc1.weight.copy_(lo_fc1_w)
                ds_lo_fc1.bias.copy_(lo_fc1_b)
                ds_lo_fc2.weight.copy_(lo_fc2_w)
                ds_lo_fc2.bias.copy_(hi_fc2.bias)
        if model.model.visual.deepstack_low_res_merger_list:
            print(
                f"[init] {len(model.model.visual.deepstack_low_res_merger_list)} "
                f"deepstack low-res mergers initialised from merger (Kronecker)"
            )

    return model

@dataclass
class DualBranchSample:
    image_path: str
    messages: list[dict]
    response: str

def load_jsonl(path: str) -> list[DualBranchSample]:
    samples: list[DualBranchSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON on line {line_no} of {path}: {e}") from e
            samples.append(
                DualBranchSample(
                    image_path=d["image_path"],
                    messages=d["messages"],
                    response=d["response"],
                )
            )
    return samples

DEFAULT_DOCVQA_INSTRUCTION = (
    "Read the document in the image and answer the question with a short "
    "spans of text taken verbatim from the document. If the answer is not "
    "present, reply with 'unanswerable'."
)

def _docvqa_messages(question: str, instruction: str = DEFAULT_DOCVQA_INSTRUCTION):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"{instruction}\n\nQuestion: {question.strip()}"},
            ],
        }
    ]

def _materialise_image(
    image_field,
    cache_dir: str,
    doc_id: str,
    qid: str,
) -> str:
    import hashlib
    import io
    import os
    from pathlib import Path

    if isinstance(image_field, dict):
        blob = image_field.get("bytes")
        if blob is None:
            raise ValueError(
                "image field has no 'bytes' key; expected Hugging Face "
                "Image feature layout. Got keys: "
                f"{list(image_field.keys())}"
            )
    elif isinstance(image_field, (bytes, bytearray, memoryview)):
        blob = bytes(image_field)
    else:
        raise TypeError(
            f"unsupported image field type: {type(image_field).__name__}; "
            "expected dict with 'bytes' or raw bytes."
        )

    digest = hashlib.sha256(blob).hexdigest()[:16]
    safe_doc = "".join(c for c in str(doc_id) if c.isalnum() or c in "-_") or "doc"
    safe_qid = "".join(c for c in str(qid) if c.isalnum() or c in "-_") or "q"
    out_path = Path(cache_dir) / f"{safe_doc}__{safe_qid}__{digest}.png"
    if out_path.exists() and out_path.stat().st_size > 0:
        return str(out_path)

    from PIL import Image

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    img = Image.open(io.BytesIO(blob))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(out_path, format="PNG")
    return str(out_path)

def _iter_parquet_rows(paths: list[str]):
    import glob as _glob
    import os

    import pyarrow.parquet as pq

    resolved: list[str] = []
    for p in paths:
        if any(ch in p for ch in "*?[]"):
            matches = sorted(_glob.glob(p))
            if not matches:
                raise FileNotFoundError(
                    f"No parquet files matched glob pattern: {p!r}"
                )
            resolved.extend(matches)
        elif os.path.isdir(p):
            matches = sorted(_glob.glob(os.path.join(p, "*.parquet")))
            if not matches:
                raise FileNotFoundError(
                    f"No .parquet files found under directory: {p!r}"
                )
            resolved.extend(matches)
        elif os.path.isfile(p):
            resolved.append(p)
        else:
            raise FileNotFoundError(f"Parquet path not found: {p!r}")

    seen_files: set[str] = set()
    for fp in resolved:
        fp_abs = os.path.abspath(fp)
        if fp_abs in seen_files:
            continue
        seen_files.add(fp_abs)
        table = pq.read_table(fp_abs)
        for row in table.to_pylist():
            yield fp_abs, row

def load_parquet_samples(
    parquet_paths: list[str],
    cache_dir: str,
    instruction: str = DEFAULT_DOCVQA_INSTRUCTION,
    expand_per_answer: bool = True,
    max_samples: int | None = None,
    shuffle_seed: int | None = 0,
) -> list[DualBranchSample]:
    import os

    samples: list[DualBranchSample] = []
    os.makedirs(cache_dir, exist_ok=True)

    n_rows = 0
    n_no_image = 0
    n_no_question = 0
    n_no_answer = 0
    for _, row in _iter_parquet_rows(parquet_paths):
        n_rows += 1
        image_field = row.get("image")
        if image_field is None:
            n_no_image += 1
            continue

        question = row.get("question")
        if not question or not str(question).strip():
            n_no_question += 1
            continue

        answers = row.get("answers") or []
        if isinstance(answers, (tuple, set)):
            answers = list(answers)
        if not isinstance(answers, list):
            answers = [str(answers)]
        answers = [str(a).strip() for a in answers if a is not None and str(a).strip()]
        if not answers:
            n_no_answer += 1
            continue

        qid = row.get("questionId") or row.get("question_id") or f"row{n_rows}"
        doc_id = row.get("docId") or row.get("doc_id") or f"doc{n_rows}"

        try:
            image_path = _materialise_image(image_field, cache_dir, doc_id, qid)
        except Exception as e:
            print(
                f"[load_parquet_samples] skip row qid={qid}: cannot decode "
                f"image ({type(e).__name__}: {e})"
            )
            continue

        messages = _docvqa_messages(question, instruction=instruction)
        if expand_per_answer:
            for ans in answers:
                samples.append(
                    DualBranchSample(
                        image_path=image_path,
                        messages=messages,
                        response=ans,
                    )
                )
        else:
            samples.append(
                DualBranchSample(
                    image_path=image_path,
                    messages=messages,
                    response=" / ".join(answers),
                )
            )

        if max_samples is not None and len(samples) >= max_samples:
            break

    if shuffle_seed is not None and len(samples) > 1:
        import random
        rng = random.Random(shuffle_seed)
        rng.shuffle(samples)

    print(
        f"[load_parquet_samples] scanned {n_rows} rows from "
        f"{len(parquet_paths)} parquet path(s); produced {len(samples)} "
        f"samples. skipped: no_image={n_no_image}, no_question={n_no_question}, "
        f"no_answer={n_no_answer}. image cache = {cache_dir}"
    )
    return samples

def detect_data_format(path: str) -> str:
    import glob as _glob
    import os

    if any(ch in path for ch in "*?[]"):
        matches = _glob.glob(path)
        if not matches:
            raise FileNotFoundError(f"No files matched pattern: {path!r}")
        exts = {os.path.splitext(m)[1].lower() for m in matches}
        if exts == {".parquet"}:
            return "parquet"
        if exts == {".jsonl"}:
            return "jsonl"
        raise ValueError(
            f"Glob {path!r} resolves to mixed extensions {exts}; "
            "expected either all .parquet or all .jsonl."
        )

    if os.path.isdir(path):
        files = sorted(_glob.glob(os.path.join(path, "*.parquet")))
        if files:
            return "parquet"
        files = sorted(_glob.glob(os.path.join(path, "*.jsonl")))
        if files:
            return "jsonl"
        raise ValueError(
            f"Directory {path!r} contains neither *.parquet nor *.jsonl."
        )

    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet":
        return "parquet"
    if ext == ".jsonl":
        return "jsonl"
    raise ValueError(
        f"Cannot infer data format from extension {ext!r} of {path!r}; "
        "expected .parquet or .jsonl."
    )

class DualBranchVLDataset(Dataset):

    def __init__(
        self,
        samples: list[DualBranchSample],
        processor,
        max_length: int = 4096,
        verify_images: bool = True,
        verify_sample_size: int = -1,
        drop_bad: bool = True,
        dropped_log_path: str | None = None,
    ):
        self.samples = samples
        self.processor = processor
        self.max_length = max_length

        if verify_images:
            self._verify_and_drop_bad(
                sample_size=verify_sample_size,
                drop=drop_bad,
                dropped_log_path=dropped_log_path,
            )

    def _verify_and_drop_bad(
        self,
        sample_size: int = -1,
        drop: bool = True,
        dropped_log_path: str | None = None,
    ) -> list[tuple[int, str, str]]:
        from PIL import Image, UnidentifiedImageError

        n = len(self.samples)
        if sample_size == 0:
            import random
            random.seed(0)
            probe_n = min(200, n)
            indices = random.sample(range(n), probe_n) if probe_n < n else list(range(n))
            mode = f"random probe of {probe_n} samples"
        elif sample_size < 0:
            indices = list(range(n))
            mode = f"all {n} samples"
        else:
            probe_n = min(sample_size, n)
            indices = list(range(probe_n))
            mode = f"first {probe_n} samples"

        bad: list[tuple[int, str, str]] = []
        for i in indices:
            p = self.samples[i].image_path
            try:
                with Image.open(p) as im:
                    im.verify()
            except FileNotFoundError as e:
                bad.append((i, p, f"FileNotFoundError: {e}"))
            except (UnidentifiedImageError, OSError) as e:
                bad.append((i, p, f"{type(e).__name__}: {e}"))
            except Exception as e:
                bad.append((i, p, f"{type(e).__name__}: {e}"))

        if not bad:
            print(f"[DualBranchVLDataset] image check OK ({mode}) — "
                  f"no bad samples, nothing to drop")
            return bad

        bad_idx = {idx for idx, _, _ in bad}
        n_before = len(self.samples)

        if drop:
            self.samples = [s for i, s in enumerate(self.samples) if i not in bad_idx]
            n_after = len(self.samples)
            print(
                f"[DualBranchVLDataset] ⚠ image check ({mode}) found "
                f"{len(bad)} bad sample(s) — DROPPED them. "
                f"Dataset size: {n_before} → {n_after}."
            )
            for idx, p, reason in bad[:20]:
                print(f"    dropped sample[{idx}]  image_path = {p}")
                print(f"      reason: {reason}")
            if len(bad) > 20:
                print(f"    ... ({len(bad) - 20} more, truncated in log)")
        else:
            print(
                f"[DualBranchVLDataset] ⚠ image check ({mode}) found "
                f"{len(bad)} bad sample(s) — kept them because "
                f"`drop_bad=False`. Training will likely crash when one of "
                f"these is sampled."
            )
            for idx, p, reason in bad[:20]:
                print(f"    bad sample[{idx}]  image_path = {p}")
                print(f"      reason: {reason}")
            if len(bad) > 20:
                print(f"    ... ({len(bad) - 20} more, truncated)")

        if dropped_log_path and drop and bad:
            try:
                import json
                with open(dropped_log_path, "w") as f:
                    for idx, p, reason in bad:
                        rec = {
                            "original_index": idx,
                            "image_path": p,
                            "reason": reason,
                            "hint": "find this row in your source JSONL "
                                    "and either fix the image or drop it",
                        }
                        f.write(json.dumps(rec) + "\n")
                print(f"[DualBranchVLDataset] dropped-sample manifest written to "
                      f"{dropped_log_path}")
            except Exception as e:
                print(f"[DualBranchVLDataset] could not write dropped log "
                      f"to {dropped_log_path}: {e!r}")

        return bad

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        n = len(self.samples)
        for attempt in range(min(8, n)):
            try_idx = (idx + attempt) % n
            if try_idx != idx:
                try:
                    from PIL import Image
                    with Image.open(self.samples[try_idx].image_path) as im:
                        im.verify()
                except Exception:
                    continue
            try:
                return self._load_sample(try_idx)
            except Exception as e:
                import warnings
                warnings.warn(
                    f"[DualBranchVLDataset] __getitem__ failed for "
                    f"sample[{try_idx}] (image_path="
                    f"{self.samples[try_idx].image_path!r}): "
                    f"{type(e).__name__}: {e}. Skipping to next sample."
                )
                continue
        raise RuntimeError(
            f"[DualBranchVLDataset] could not load any sample in a "
            f"window of {min(8, n)} starting at index {idx}; the dataset "
            f"appears to be fully corrupt. Re-run with `verify_images=True, "
            f"verify_sample_size=-1, drop_bad=True` to see what's wrong."
        )

    def _load_sample(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        import warnings
        image = Image.open(sample.image_path).convert("RGB")
        try:
            probe = self.processor(
                text=[""],
                images=[image],
                return_tensors="pt",
                padding=False,
                truncation=False,
            )
            if isinstance(probe, tuple):
                _text_in, vis_in = probe
            else:
                vis_in = probe
            hi_grid_thw = vis_in["image_grid_thw"]
            low_res_images = self.processor.build_low_res_images(
                [image], image_grid_thw=hi_grid_thw
            )
            low_res_image = low_res_images[0]
        except AttributeError as e:
            warnings.warn(
                f"[DualBranchVLDataset] processor missing "
                f"`build_low_res_images` or `image_grid_thw` ({e!r}); "
                f"falling back to fixed-ratio `_build_low_res_pil(0.5)`. "
                f"The lo-res branch is guaranteed to be 1/4 the area of "
                f"hi-res but the `token_budget` field is then ignored."
            )
            low_res_image = self.processor._build_low_res_pil(
                image, self.processor.low_res_downsample_ratio
            )
        except Exception as e:
            warnings.warn(
                f"[DualBranchVLDataset] smart-path lo-res build failed with "
                f"{type(e).__name__}: {e!r}; falling back to fixed-ratio "
                f"`_build_low_res_pil(0.5)`."
            )
            low_res_image = self.processor._build_low_res_pil(
                image, self.processor.low_res_downsample_ratio
            )

        prompt_text = self.processor.apply_chat_template(
            sample.messages, tokenize=False, add_generation_prompt=True
        )
        full_text = prompt_text + sample.response + "<|im_end|>\n"

        full_out = self.processor(
            text=[full_text],
            images=[image],
            images_low=[low_res_image],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        if isinstance(full_out, tuple):
            text_inputs, vision_inputs = full_out
        else:
            text_inputs, vision_inputs = full_out, {}

        prompt_out = self.processor(
            text=[prompt_text],
            images=[image],
            images_low=[low_res_image],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        prompt_len = (
            prompt_out[0]["input_ids"].shape[1]
            if isinstance(prompt_out, tuple)
            else prompt_out["input_ids"].shape[1]
        )

        input_ids: torch.Tensor = text_inputs["input_ids"][0]
        attention_mask: torch.Tensor = text_inputs["attention_mask"][0]

        if "mm_token_type_ids" in text_inputs:
            mm_token_type_ids: torch.Tensor = text_inputs["mm_token_type_ids"][0]
        else:
            image_pad_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            mm_token_type_ids = (input_ids == image_pad_id).to(torch.long)

        labels = input_ids.clone()
        labels[:prompt_len] = -100

        answer_mask = (labels != -100).long()
        answer_mask[attention_mask == 0] = 0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "labels": labels,
            "answer_mask": answer_mask,
            "pixel_values": vision_inputs["pixel_values"],
            "image_grid_thw": vision_inputs["image_grid_thw"],
            "pixel_values_low": vision_inputs["pixel_values_low"],
            "image_grid_thw_low": vision_inputs["image_grid_thw_low"],
        }

def dual_branch_collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    max_len = max(b["input_ids"].size(0) for b in batch)
    bs = len(batch)
    pad_id = 0
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    answer_mask = torch.zeros((bs, max_len), dtype=torch.long)
    mm_token_type_ids = torch.zeros((bs, max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["input_ids"].size(0)
        input_ids[i, :L] = b["input_ids"]
        attention_mask[i, :L] = b["attention_mask"]
        labels[i, :L] = b["labels"]
        answer_mask[i, :L] = b["answer_mask"]
        mm_token_type_ids[i, :L] = b["mm_token_type_ids"]

    pixel_values = torch.cat([b["pixel_values"] for b in batch], dim=0)
    image_grid_thw = torch.cat([b["image_grid_thw"] for b in batch], dim=0)
    pixel_values_low = torch.cat([b["pixel_values_low"] for b in batch], dim=0)
    image_grid_thw_low = torch.cat([b["image_grid_thw_low"] for b in batch], dim=0)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "labels": labels,
        "answer_mask": answer_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "pixel_values_low": pixel_values_low,
        "image_grid_thw_low": image_grid_thw_low,
    }

def _get_visual_module(model) -> torch.nn.Module:
    inner = getattr(model, "module", model)
    if hasattr(inner, "get_base_model"):
        inner = inner.get_base_model()
    return inner.model.visual

class DualBranchTrainer(Trainer):

    def __init__(
        self,
        *args,
        loss_schedule: str = "full",
        loss_weights: dict[str, float] | None = None,
        ds_aux_weight: float = 0.3,
        gate_warmup_steps: int = 500,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert loss_schedule in ("warmup", "full", "main_only"), loss_schedule
        self.loss_schedule = loss_schedule
        self.gate_warmup_steps = gate_warmup_steps
        self.ds_aux_weight = float(ds_aux_weight)
        self.loss_weights = loss_weights or {
            "lm": 1.0,
            "div": 0.01,
            "gate": 0.001,
            "nov": 0.001,
        }

    def compute_loss(
        self,
        model,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        inputs.pop("answer_mask", None)

        outputs = model(**inputs)
        lm_loss = outputs.loss

        visual = _get_visual_module(model)
        qeo_main = getattr(visual, "_last_query_extractor_output", None)
        qeo_ds_list = getattr(visual, "_last_deepstack_query_outputs", None) or []

        include_novelty = self.loss_schedule in ("full", "warmup")
        use_gate = self._use_gate_loss()

        aux_main = compute_aux_losses_from_qeos(
            qeo_main,
            target_mean=0.5,
            target_norm=8.0,
            include_novelty=include_novelty,
        )

        aux_ds = compute_aux_losses_from_qeos(
            qeo_ds_list,
            target_mean=0.5,
            target_norm=8.0,
            include_novelty=include_novelty,
        )

        w = self.loss_weights
        total = w["lm"] * lm_loss
        if "div" in aux_main:
            total = total + w["div"] * aux_main["div"]
        if "nov" in aux_main and include_novelty:
            total = total + w["nov"] * aux_main["nov"]
        if "gate" in aux_main and use_gate:
            total = total + w["gate"] * aux_main["gate"]
        if self.ds_aux_weight != 0.0:
            ds_w = self.ds_aux_weight
            if "div" in aux_ds:
                total = total + ds_w * w["div"] * aux_ds["div"]
            if "nov" in aux_ds and include_novelty:
                total = total + ds_w * w["nov"] * aux_ds["nov"]
            if "gate" in aux_ds and use_gate:
                total = total + ds_w * w["gate"] * aux_ds["gate"]

        if (
            self.state.global_step % max(1, self.args.logging_steps) == 0
            and self.state.global_step > 0
        ):
            log: dict[str, float] = {"lm": lm_loss.item()}

        return (total, outputs) if return_outputs else total

    def _use_gate_loss(self) -> bool:
        if self.loss_schedule == "warmup":
            return self.state.global_step >= self.gate_warmup_steps
        if self.loss_schedule == "full":
            return True
        if self.loss_schedule == "main_only":
            return True
        return False

def freeze_for_warmup(model) -> dict[str, int]:
    trainable = 0
    frozen = 0
    for n, p in model.named_parameters():
        if "visual.blocks" in n or "visual.merger" in n:
            p.requires_grad = False
        elif "model.language_model" in n or "lm_head" in n:
            p.requires_grad = False
        else:
            p.requires_grad = True
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return {"trainable": trainable, "frozen": frozen}

def freeze_for_warmup_v2(model) -> dict[str, int]:
    trainable = 0
    frozen = 0
    lora = 0
    for n, p in model.named_parameters():
        is_blocks = ("visual.blocks" in n) or ("visual.low_res_blocks" in n)
        is_pretrained_merger = (
            ("visual.merger." in n) or ("visual.deepstack_merger_list" in n)
        )
        is_lora = ("lora_A" in n) or ("lora_B" in n)
        is_lm = ("model.language_model" in n) or ("lm_head" in n)

        in_pretrained_vision = is_blocks or is_pretrained_merger
        if is_lm:
            p.requires_grad = False
        elif in_pretrained_vision:
            p.requires_grad = bool(is_lora)
        else:
            p.requires_grad = True

        if p.requires_grad:
            trainable += p.numel()
            if is_lora:
                lora += p.numel()
        else:
            frozen += p.numel()
    return {"trainable": trainable, "frozen": frozen, "lora": lora}

def freeze_for_finetuning(model, freeze_lm: bool = False) -> dict[str, int]:
    trainable = 0
    frozen = 0
    for n, p in model.named_parameters():
        if freeze_lm and ("model.language_model" in n or "lm_head" in n):
            p.requires_grad = False
        else:
            p.requires_grad = True
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return {"trainable": trainable, "frozen": frozen}

def freeze_for_llm_only(model) -> dict[str, int]:
    trainable = 0
    frozen = 0
    for n, p in model.named_parameters():
        is_llm = ("model.language_model" in n) or ("lm_head" in n)
        p.requires_grad = bool(is_llm)
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return {"trainable": trainable, "frozen": frozen}

def _qeo_aux_dict(
    qeo,
    target_mean: float = 0.5,
    target_norm: float = 8.0,
    include_novelty: bool = True,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    out["div"] = F.cosine_similarity(qeo.hi_summary, qeo.lo_summary, dim=-1).pow(2).mean()
    out["gate"] = (qeo.gate.mean() - target_mean).pow(2)
    if include_novelty:
        out["nov"] = (qeo.novelty.norm(dim=-1).mean() - target_norm).pow(2)
    return out

def compute_aux_losses_from_qeos(
    qeos,
    target_mean: float = 0.5,
    target_norm: float = 8.0,
    include_novelty: bool = True,
) -> dict[str, torch.Tensor]:
    if qeos is None:
        return {}
    qeo_list = qeos if isinstance(qeos, (list, tuple)) else [qeos]
    if len(qeo_list) == 0:
        return {}

    per_qeo = [
        _qeo_aux_dict(
            q, target_mean=target_mean,
            target_norm=target_norm, include_novelty=include_novelty,
        )
        for q in qeo_list
    ]
    keys = set().union(*(d.keys() for d in per_qeo))
    return {k: torch.stack([d[k] for d in per_qeo if k in d]).mean() for k in keys}

def kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    answer_mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    s = student_logits[..., :-1, :].contiguous()
    t = teacher_logits[..., :-1, :].contiguous()
    m = answer_mask[..., 1:].contiguous().bool()

    s_log = F.log_softmax(s / temperature, dim=-1)
    t_prob = F.softmax(t / temperature, dim=-1)
    kl = F.kl_div(s_log, t_prob, reduction="none").sum(dim=-1)
    masked = (kl * m).sum() / m.sum().clamp(min=1)
    return masked * (temperature ** 2)
