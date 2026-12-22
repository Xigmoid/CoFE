
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import base64
import io
from dataclasses import dataclass
from pathlib import Path

from cofe.config import add_config_args, parse_with_config, require_paths
from glob import glob
from contextlib import nullcontext as _nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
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

def pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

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

        cap_note = f" (capped at {cap})" if cap is not None else ""
        if total_dropped := (n_bad_pdf + n_bad_page + n_missing_text):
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

DEFAULT_OCR_PROMPT = "Please transcribe all text from this document image exactly as it appears."

def format_assistant_response(gt_answer: str) -> str:
    return gt_answer

def build_messages(record: dict, prompt_template: str,
                   image: Image.Image = None) -> list[dict]:
    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_template})
    return [{"role": "user", "content": content}]

def build_messages_for_openai(record: dict, prompt_template: str,
                              image: Image.Image) -> list[dict]:
    data_url = pil_to_data_url(image)
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": prompt_template},
        ],
    }]

class InProcVLLMSampler:

    _DTYPE_ALIASES = {
        "auto": "auto",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "half": "float16",
        "float16": "float16",
        "fp32": "float32",
        "float": "float32",
        "float32": "float32",
    }

    def __init__(self, model_path: str, gpu_device: str,
                 gpu_memory_utilization: float = 0.7,
                 max_model_len: int = 16384,
                 dtype: str = "bfloat16",
                 enforce_eager: bool = True,
                 trust_remote_code: bool = True,
                 extra_args: "list[str] | None" = None):
        if not gpu_device.startswith("cuda:"):
            raise ValueError(
                f"gpu_device must look like 'cuda:N', got {gpu_device!r}"
            )
        phys = int(gpu_device.split(":")[1])
        os.environ["CUDA_VISIBLE_DEVICES"] = str(phys)
        from vllm import LLM, SamplingParams
        vllm_dtype = self._DTYPE_ALIASES.get(str(dtype).lower())
        if vllm_dtype is None:
            raise ValueError(
                f"Unrecognised dtype {dtype!r}; expected one of "
                f"{sorted(self._DTYPE_ALIASES)}."
            )
        kwargs = dict(
            model=model_path,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=vllm_dtype,
            enforce_eager=enforce_eager,
            trust_remote_code=trust_remote_code,
        )
        if extra_args:
            kwargs.update(extra_args)
        print(f"[sampler] starting in-proc vLLM on {gpu_device} "
              f"(mem_util={gpu_memory_utilization}, "
              f"max_len={max_model_len}, dtype={vllm_dtype})", flush=True)
        self.gpu_device = gpu_device
        self.sampling_params_factory = SamplingParams
        self.llm = LLM(**kwargs)
        print(f"[sampler] vLLM ready on {gpu_device}", flush=True)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code,
        )
        self.served_model_name = "inproc_student_sampler"

    def sample(self, prompt_text: str, image: "Image.Image",
               n_tokens: int, temperature: float) -> str:
        from qwen_vl_utils import process_vision_info
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": pil_to_data_url(image)}},
                {"type": "text", "text": prompt_text},
            ],
        }]
        sp = self.sampling_params_factory(
            temperature=temperature, top_p=1.0, n=1,
            max_tokens=n_tokens,
        )
        out = self.llm.chat(messages, sp)
        if not out:
            return ""
        try:
            return out[0].outputs[0].text or ""
        except Exception:
            return ""

    def reload_weights(self, hf_student) -> float:
        import time as _time
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        t0 = _time.time()
        raw = hf_student.module if hasattr(hf_student, "module") \
            else hf_student
        sd = {k: v.detach().to("cpu", non_blocking=False)
              for k, v in raw.state_dict().items()}
        try:
            self.llm.collective_rpc("load_weights", args=(sd,))
            return _time.time() - t0
        except TypeError:
            pairs = [(name, tensor) for name, tensor in sd.items()]
            self.llm.collective_rpc("load_weights", args=(pairs,))
            return _time.time() - t0

    def shutdown(self) -> None:
        try:
            self.llm.shutdown()
        except Exception:
            try:
                del self.llm
            except Exception:
                pass

class VLLMClient:

    def __init__(self, base_url: str, api_key: str, model_name: str):
        import openai
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key,
                                     max_retries=3, timeout=60.0)
        self.model_name = model_name

    def sample(self, prompt_text: str, image: Image.Image,
               n_tokens: int, temperature: float,
               data_url: str | None = None) -> str:
        image_part = ({"type": "image_url",
                       "image_url": {"url": data_url or pil_to_data_url(image)}})
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{
                "role": "user",
                "content": [
                    image_part,
                    {"type": "text", "text": prompt_text},
                ],
            }],
            max_tokens=n_tokens,
            temperature=temperature,
            top_p=1.0,
            n=1,
            extra_body={"add_generation_prompt": True},
        )
        if not resp.choices:
            return ""
        return resp.choices[0].message.content or ""

    def sampled_token_logprobs(self, prompt_text: str, image: Image.Image,
                                 n_tokens: int, temperature: float,
                                 data_url: str | None = None) -> list[int]:
        return self.sample(prompt_text, image, n_tokens, temperature,
                            data_url=data_url)

def _teacher_sampled_logprobs_http(teacher_client: "VLLMClient",
                                     prompt_text: str, image: Image.Image,
                                     sampled_text: str,
                                     n_tokens: int,
                                     temperature: float) -> list[float]:
    data_url = pil_to_data_url(image)
    try:
        resp = teacher_client.client.chat.completions.create(
            model=teacher_client.model_name,
            messages=[
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt_text},
                ]},
                {"role": "assistant", "content": sampled_text},
            ],
            max_tokens=1,
            temperature=temperature if temperature > 0 else 1.0,
            logprobs=True,
            top_logprobs=1,
            extra_body={"continue_final_message": True},
        )
        out = []
        for c in resp.choices[0].logprobs.content:
            out.append(float(c.logprob))
        return out[:n_tokens]
    except Exception as e:
        try:
            resp = teacher_client.client.chat.completions.create(
                model=teacher_client.model_name,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt_text + "\n\n" + sampled_text},
                ]}],
                max_tokens=1,
                temperature=temperature if temperature > 0 else 1.0,
                logprobs=True,
                top_logprobs=1,
            )
            out = [float(c.logprob) for c in resp.choices[0].logprobs.content]
            return out[:n_tokens]
        except Exception as e2:
            raise RuntimeError(
                f"Teacher HTTP logprobs failed (both multi-turn and "
                f"append fallbacks): {e2}"
            ) from e2

def _resolve_vl_model_class():
    import transformers
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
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
    raise ImportError("No suitable Qwen-VL class found in this transformers version.")

def load_student(model_path: str, device: str, dtype: torch.dtype,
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
    print(f"[model] student loaded on {device} via {cls_name}", flush=True)
    return model, processor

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

def token_kl(teacher_logits: torch.Tensor,
             student_logits: torch.Tensor,
             mode: str, k: int = 0):
    if mode not in {"reverse", "forward"}:
        raise ValueError(f"kl_mode must be reverse|forward, got {mode!r}")
    if teacher_logits.device != student_logits.device:
        teacher_logits = teacher_logits.to(student_logits.device)

    if k and k > 0:
        topk_vals, topk_ids = teacher_logits.topk(k, dim=-1)
        student_vals = student_logits.gather(-1, topk_ids)
        teacher_log_probs = F.log_softmax(topk_vals, dim=-1)
        student_log_probs = F.log_softmax(student_vals, dim=-1)
    else:
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
        student_log_probs = F.log_softmax(student_logits, dim=-1)

    if mode == "reverse":
        p_ref = teacher_log_probs.exp()
        return (p_ref * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    p_ref = student_log_probs.exp()
    return (p_ref * (student_log_probs - teacher_log_probs)).sum(dim=-1)

def token_kl_sampled_only(teacher_logprob_per_pos: torch.Tensor,
                            student_text_token_ids: torch.Tensor,
                            student_logits: torch.Tensor) -> torch.Tensor:
    if teacher_logprob_per_pos.device != student_logits.device:
        teacher_logprob_per_pos = teacher_logprob_per_pos.to(student_logits.device)
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    student_sampled_logprob = student_log_probs.gather(
        -1, student_text_token_ids.unsqueeze(-1),
    ).squeeze(-1)
    return teacher_logprob_per_pos - student_sampled_logprob.squeeze(0)

def parse_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[s]

def train(args):
    if not torch.cuda.is_available():
        print("[error] CUDA required.", file=sys.stderr)
        return 1

    import torch.distributed as dist
    if "RANK" not in os.environ:
        os.environ["RANK"] = "0"
        os.environ["LOCAL_RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", args.master_port)
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    is_rank0 = (rank == 0)
    torch.cuda.set_device(local_rank)
    student_device = f"cuda:{local_rank}"
    if is_rank0:
        print(f"[ddp  ] world_size={world_size}  ranks: {list(range(world_size))}",
              flush=True)

    args.vllm_student_gpu = (
        args.vllm_student_gpu or os.environ.get("VLLM_STUDENT_GPU") or "cuda:0"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.tb_dir:
        args.tb_dir = str(out_dir / "tb")
    elif not os.path.isabs(args.tb_dir):
        args.tb_dir = str(out_dir / args.tb_dir)

    inproc_sampler = None
    if is_rank0:
        inproc_sampler = InProcVLLMSampler(
            model_path=args.student_model,
            gpu_device=args.vllm_student_gpu,
            gpu_memory_utilization=args.vllm_student_mem_util,
            max_model_len=args.vllm_max_model_len,
            dtype=args.dtype,
            enforce_eager=True,
            trust_remote_code=True,
        )

    teacher_client = VLLMClient(
        base_url=args.teacher_base_url,
        api_key=args.teacher_api_key,
        model_name=args.teacher_model_name,
    )
    if is_rank0:
        try:
            teacher_client.client.models.list()
            print(f"[teach] connected to {args.teacher_base_url}", flush=True)
        except Exception as e:
            print(f"[error] cannot reach teacher at {args.teacher_base_url}: {e}",
                  file=sys.stderr)
            if inproc_sampler is not None:
                inproc_sampler.shutdown()
            dist.destroy_process_group()
            return 1

    if is_rank0:
        print(f"[model] loading student {args.student_model} on {student_device}",
              flush=True)
    student, processor = load_student(
        args.student_model, student_device, parse_dtype(args.dtype),
        args.attn_impl,
    )

    from torch.nn.parallel import DistributedDataParallel as DDP
    student = DDP(student, device_ids=[local_rank], output_device=local_rank,
                   find_unused_parameters=False)
    student.train()

    if args.grad_ckpt and hasattr(student, "gradient_checkpointing_enable"):
        target = student.module if hasattr(student, "module") else student
        target.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(target, "enable_input_require_grads"):
            target.enable_input_require_grads()
        if is_rank0:
            print("[grad ] gradient checkpointing enabled (use_reentrant=False)",
                  flush=True)

    image_token_ids = tuple(sorted(gather_image_token_ids(processor)))
    if is_rank0:
        print(f"[mask ] image token ids: {image_token_ids}", flush=True)

    cfg = OPDCfg(
        max_new_tokens=args.max_new_tokens,
        sampling_temperature=args.sampling_temperature,
        kl_temperature=args.kl_temperature,
        grad_clip=args.grad_clip,
        image_token_ids=image_token_ids,
        kl_mode=args.kl_mode,
        sft_alpha=args.sft_alpha,
        kl_topk=args.kl_topk,
        teacher_render_dpi=args.teacher_render_dpi,
        student_render_dpi=args.student_render_dpi,
    )

    tb_writer = None
    train_log_fp = None
    if is_rank0:
        if args.tb_dir:
            tb_path = os.path.join(args.tb_dir, "tb")
            os.makedirs(tb_path, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=tb_path)
            print(f"[tb   ] tensorboard logs -> {tb_path}", flush=True)
        if not args.no_train_log_jsonl:
            train_log_path = os.path.join(out_dir, "train_log.jsonl")
            train_log_fp = open(train_log_path, "a", encoding="utf-8")
            print(f"[log  ] per-step JSONL metrics -> {train_log_path}", flush=True)

    from torch.utils.data.distributed import DistributedSampler
    dataset = ManifestDataset(args.manifest, max_samples=args.max_samples)
    if is_rank0:
        print(f"[data ] {len(dataset)} samples from {args.manifest}", flush=True)
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True,
        seed=0,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        collate_fn=identity_collate,
                        num_workers=args.num_workers)

    optim = torch.optim.AdamW(
        student.parameters(), lr=args.lr,
        betas=(0.9, 0.95), weight_decay=args.weight_decay,
    )

    global_step = 0
    accum_count = 0
    optim.zero_grad()
    t_start = time.time()
    log_loss, log_kl, log_nll, log_n = 0.0, 0.0, 0.0, 0

    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        sampler.set_epoch(epoch)
        for batch in loader:
            sampled_text = None
            sampled_ids = None
            if is_rank0:
                try:
                    rec0 = batch[0]
                    student_img0 = render_pdf_page(
                        rec0["pdf_file"], rec0["page"],
                        dpi=cfg.student_render_dpi,
                    )
                    student_messages0 = build_messages(
                        rec0, args.prompt_template, student_img0,
                    )
                    student_text0 = processor.tokenizer.apply_chat_template(
                        student_messages0, tokenize=False,
                        add_generation_prompt=True,
                    )
                    sampled_text = inproc_sampler.sample(
                        student_text0, student_img0,
                        n_tokens=cfg.max_new_tokens,
                        temperature=cfg.sampling_temperature,
                    )
                except Exception as e:
                    print(f"[err ] student sample failed: {e}", flush=True)
                    sampled_text = None
                if sampled_text:
                    sampled_ids = processor.tokenizer.encode(
                        sampled_text, add_special_tokens=False,
                    )
            G = len(sampled_ids) if sampled_ids is not None else 0
            G_tensor = torch.tensor([G], dtype=torch.long, device=student_device)
            dist.broadcast(G_tensor, src=0)
            G = int(G_tensor.item())
            if G == 0:
                continue
            if is_rank0:
                flat_ids = sampled_ids
                if isinstance(flat_ids, list) and flat_ids \
                        and isinstance(flat_ids[0], (list, tuple)):
                    flat_ids = [t for sub in flat_ids for t in sub]
                ids_tensor = torch.tensor(
                    list(flat_ids), dtype=torch.long, device=student_device,
                ).reshape(-1)
                if ids_tensor.numel() < G:
                    ids_tensor = torch.nn.functional.pad(
                        ids_tensor, (0, G - ids_tensor.numel()),
                    )
                elif ids_tensor.numel() > G:
                    ids_tensor = ids_tensor[:G]
            else:
                ids_tensor = torch.empty(G, dtype=torch.long, device=student_device)
            dist.broadcast(ids_tensor, src=0)
            sampled_ids_tensor = ids_tensor.unsqueeze(0)

            try:
                out = opd_step_ddp(
                    teacher_client, student, processor, batch,
                    args.prompt_template, cfg, student_device,
                    sampled_ids_tensor, G,
                )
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
                continue
            except Exception as e:
                if is_rank0:
                    import traceback as _tb
                    print(f"[err ] opd_step_ddp failed: "
                          f"{type(e).__name__}: {e}", flush=True)
                    _tb.print_exc()
                torch.cuda.empty_cache()
                continue
            if out is None:
                continue
            loss, kl_val, nll_val = out
            (loss / args.grad_accum).backward()
            metric_tensor = torch.tensor(
                [loss.item(), kl_val.item(), nll_val.item()],
                device=student_device,
            )
            dist.all_reduce(metric_tensor, op=dist.ReduceOp.SUM)
            metric_tensor /= world_size
            log_loss += metric_tensor[0].item()
            log_kl += metric_tensor[1].item()
            log_nll += metric_tensor[2].item()
            log_n += 1
            global_step += 1
            accum_count += 1

            if accum_count % args.grad_accum == 0:
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(student.parameters(),
                                                     cfg.grad_clip)
                optim.step()
                optim.zero_grad()
                if is_rank0 and inproc_sampler is not None \
                        and args.reload_every \
                        and (accum_count // args.grad_accum) % args.reload_every == 0:
                    try:
                        t_reload = inproc_sampler.reload_weights(student.module)
                        print(f"[sync ] reload_student_weights: {t_reload:.2f}s",
                              flush=True)
                    except Exception as e:
                        print(f"[sync ] reload_weights failed: "
                              f"{type(e).__name__}: {e}", flush=True)

            if is_rank0 and global_step % args.log_steps == 0:
                avg_loss = log_loss / max(log_n, 1)
                avg_kl = log_kl / max(log_n, 1)
                avg_nll = log_nll / max(log_n, 1)
                elapsed = time.time() - t_start
                qps = global_step / elapsed if elapsed > 0 else 0.0
                msg = (f"[step {global_step:>6d}] loss={avg_loss:.4f}  "
                       f"kl={avg_kl:.4f}  nll={avg_nll:.4f}  qps={qps:.2f}")
                print(msg, flush=True)
                if train_log_fp is not None:
                    import json as _json
                    import datetime as _dt
                    try:
                        cur_lr = optim.param_groups[0]["lr"]
                    except Exception:
                        cur_lr = float(args.lr)
                    record = {
                        "step": int(global_step),
                        "loss": float(avg_loss),
                        "kl": float(avg_kl),
                        "nll": float(avg_nll),
                        "sft_alpha": float(cfg.sft_alpha),
                        "qps": float(qps),
                        "lr": float(cur_lr),
                        "world_size": int(world_size),
                        "timestamp": _dt.datetime.utcnow().isoformat() + "Z",
                    }
                    train_log_fp.write(_json.dumps(record, ensure_ascii=False) + "\n")
                    train_log_fp.flush()
                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", avg_loss, global_step)
                    tb_writer.add_scalar("train/kl", avg_kl, global_step)
                    tb_writer.add_scalar("train/nll", avg_nll, global_step)
                    tb_writer.add_scalar("train/learning_rate",
                                         optim.param_groups[0]["lr"], global_step)
                    tb_writer.add_scalar("train/qps", qps, global_step)
                log_loss, log_kl, log_nll, log_n = 0.0, 0.0, 0.0, 0

            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break

    if is_rank0:
        student.module.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)
        print(f"\n[done] final weights saved to {out_dir}", flush=True)
    dist.barrier()

    if tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()

    if is_rank0 and inproc_sampler is not None:
        try:
            inproc_sampler.shutdown()
            print("[shutdown] in-proc vLLM sampler stopped", flush=True)
        except Exception as e:
            print(f"[shutdown] in-proc vLLM cleanup failed: {e}",
                  flush=True)
    if train_log_fp is not None:
        try:
            train_log_fp.flush()
            train_log_fp.close()
        except Exception:
            pass

    dist.destroy_process_group()
    return 0

def opd_step_ddp(teacher_client, student, processor, batch, prompt_template,
                  cfg, student_device, sampled_ids_tensor, G):
    from qwen_vl_utils import process_vision_info
    if len(batch) != 1:
        raise RuntimeError(
            f"opd_step_ddp requires batch_size=1 (got {len(batch)}).")
    record = batch[0]
    pdf_path = record["pdf_file"]
    page_num = record["page"]

    try:
        student_img = render_pdf_page(pdf_path, page_num, dpi=cfg.student_render_dpi)
        teacher_img = render_pdf_page(pdf_path, page_num, dpi=cfg.teacher_render_dpi)
    except Exception as e:
        print(f"[data ] WARNING: failed to render PDF {pdf_path} page {page_num}: {e}",
              flush=True)
        return None

    student_messages = build_messages(record, prompt_template, student_img)
    student_text = processor.tokenizer.apply_chat_template(
        student_messages, tokenize=False, add_generation_prompt=True,
    )
    student_image_inputs, _ = process_vision_info(student_messages)
    if student_image_inputs and not isinstance(student_image_inputs, list):
        student_image_inputs = [student_image_inputs]
    student_inputs = processor(
        text=[student_text], images=student_image_inputs, return_tensors="pt",
    )
    if isinstance(student_inputs, tuple):
        text_part, image_part = student_inputs
        student_inputs = {**(text_part or {}), **(image_part or {})}
    student_inputs = {k: (v.to(student_device) if hasattr(v, "to") else v)
                      for k, v in student_inputs.items()}
    student_inputs["mm_token_type_ids"] = build_mm_token_type_ids(
        student_inputs["input_ids"], processor,
    )
    student_prompt_len = student_inputs["input_ids"].shape[1]

    pid_shape = tuple(student_inputs["input_ids"].shape)
    sid = sampled_ids_tensor.to(student_device)
    if sid.dim() != 2:
        print(f"[err ] sampled_ids_tensor wrong shape: {tuple(sid.shape)} "
              f"dtype={sid.dtype} (expected 2D)", flush=True)
        return None
    if student_inputs["input_ids"].dim() != 2:
        print(f"[err ] input_ids wrong shape: {pid_shape} "
              f"(expected 2D). keys={list(student_inputs.keys())}", flush=True)
        return None
    full_ids = torch.cat(
        [student_inputs["input_ids"], sid],
        dim=1,
    )
    student_inputs_full = dict(student_inputs)
    student_inputs_full["input_ids"] = full_ids
    student_inputs_full["attention_mask"] = torch.ones_like(full_ids)
    student_inputs_full["mm_token_type_ids"] = build_mm_token_type_ids(
        full_ids, processor,
    )
    student_out = student(**student_inputs_full)
    student_logits = student_out.logits
    del student_out

    teacher_text = processor.tokenizer.apply_chat_template(
        build_messages(record, prompt_template, teacher_img),
        tokenize=False, add_generation_prompt=True,
    )
    sampled_text_for_teacher = processor.tokenizer.decode(
        sampled_ids_tensor[0], skip_special_tokens=False,
    )
    try:
        teacher_logprob_list = _teacher_sampled_logprobs_http(
            teacher_client, teacher_text, teacher_img, sampled_text_for_teacher,
            n_tokens=G, temperature=cfg.sampling_temperature,
        )
    except Exception as e:
        print(f"[teach] teacher scoring failed: {type(e).__name__}: {e}",
              flush=True)
        return None
    teacher_logprob_tensor = torch.tensor(
        teacher_logprob_list, dtype=torch.float32, device=student_device,
    )
    if teacher_logprob_tensor.numel() < G:
        teacher_logprob_tensor = torch.nn.functional.pad(
            teacher_logprob_tensor, (0, G - teacher_logprob_tensor.numel()),
            value=0.0,
        )
    teacher_logprob_tensor = teacher_logprob_tensor[:G]

    student_text_logits = student_logits[
        :, student_prompt_len - 1 : student_prompt_len - 1 + G, :
    ]
    if cfg.kl_temperature != 1.0:
        T = cfg.kl_temperature
        student_text_logits = student_text_logits / T
        teacher_logprob_tensor = teacher_logprob_tensor / T
    kl = token_kl_sampled_only(
        teacher_logprob_tensor, sampled_ids_tensor, student_text_logits,
    )
    kl_loss = kl.mean() if kl.numel() > 0 else torch.zeros((), device=student_text_logits.device)

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    nll_grad_ctx = torch.no_grad() if cfg.sft_alpha == 0 else _nullcontext()
    with nll_grad_ctx:
        gt_answers = [record.get("gt_answer", "")]
        user_msg = build_messages(record, prompt_template, student_img)[0]
        full_messages_list = [
            user_msg,
            {"role": "assistant", "content": [
                {"type": "text", "text": format_assistant_response(gt_answers[0])}]},
        ]
        full_texts = [
            processor.tokenizer.apply_chat_template(full_messages_list,
                                                    tokenize=False)
        ]
        full_image_inputs, _ = process_vision_info(full_messages_list)
        if full_image_inputs and not isinstance(full_image_inputs, list):
            full_image_inputs = [full_image_inputs]
        full_inputs = processor(
            text=full_texts, images=full_image_inputs, return_tensors="pt",
        )
        if isinstance(full_inputs, tuple):
            text_part, image_part = full_inputs
            full_inputs = {**(text_part or {}), **(image_part or {})}
        full_inputs = {k: (v.to(student_device) if hasattr(v, "to") else v)
                       for k, v in full_inputs.items()}
        full_inputs["mm_token_type_ids"] = build_mm_token_type_ids(
            full_inputs["input_ids"], processor,
        )
        nll_out = student(**full_inputs)
        nll_logits = nll_out.logits.float()
        labels = full_inputs["input_ids"].clone()
        labels[labels == pad_id] = -100
        for tid in cfg.image_token_ids:
            labels[labels == tid] = -100
        prompt_only_msgs = build_messages(record, prompt_template, student_img)
        prompt_only_texts = [
            processor.tokenizer.apply_chat_template(prompt_only_msgs,
                                                    tokenize=False,
                                                    add_generation_prompt=True)
        ]
        prompt_only = processor(
            text=prompt_only_texts, images=full_image_inputs, return_tensors="pt",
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

    nll_for_total = nll_loss if cfg.sft_alpha > 0 else nll_loss.detach()
    total = (1.0 - cfg.sft_alpha) * kl_loss + cfg.sft_alpha * nll_for_total
    return total, kl_loss.detach(), nll_loss.detach()

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=False, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--student-model", required=False, default=None)
    parser.add_argument("--output-dir", required=False, default=None)

    parser.add_argument("--teacher-base-url", default=None)
    parser.add_argument("--teacher-api-key", default="dummy")
    parser.add_argument("--teacher-model-name", default="teacher")
    parser.add_argument("--teacher-max-retries", type=int, default=3)
    parser.add_argument("--teacher-request-timeout", type=float, default=60.0)

    parser.add_argument("--vllm-student-gpu", default="cuda:0")
    parser.add_argument("--vllm-student-mem-util", type=float, default=0.7)
    parser.add_argument("--vllm-max-model-len", type=int, default=16384)
    parser.add_argument("--reload-every", type=int, default=1,
                        help="How often (in optimizer steps) to push the "
                             "trained student weights back into the vLLM "
                             "sampler (in-process). Default 1.")
    parser.add_argument("--student-trainer-gpus", default=None,
                        help="Diagnostic only — the actual trainer ranks "
                             "are set by torchrun's LOCAL_RANK. Kept so "
                             "the launcher can pass it; ignored in v4.")
    parser.add_argument("--master-port", default="29501",
                        help="DDP master port for torchrun rendezvous.")

    parser.add_argument("--teacher-render-dpi", type=int, default=100)
    parser.add_argument("--student-render-dpi", type=int, default=40)

    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn-impl", default="flash_attention_2",
                        choices=["flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--prompt-template", default=DEFAULT_OCR_PROMPT)

    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--sampling-temperature", type=float, default=1.0)
    parser.add_argument("--kl-temperature", type=float, default=1.0)
    parser.add_argument("--kl-mode", default="reverse",
                        choices=["reverse", "forward"])
    parser.add_argument("--kl-topk", type=int, default=0,
                        help="No-op in v4: OpenAI logprobs don't expose "
                             "the full vocab distribution.")
    parser.add_argument("--sft-alpha", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--no-train-log-jsonl", action="store_true")
    parser.add_argument("--tb-dir", default="")
    add_config_args(parser)
    args = parse_with_config(parser, default_config='configs/distill_v4.yaml')
    require_paths(args, ['manifest', 'student_model', 'output_dir'])
    if not torch.cuda.is_available():
        print("[error] CUDA required.", file=sys.stderr)
        return 1
    return train(args)

if __name__ == "__main__":
    sys.exit(main())