
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cofe.config import add_config_args, parse_with_config, require_paths

from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


from cofe.common import (
    DualBranchSample,
    DEFAULT_DOCVQA_INSTRUCTION,
    detect_data_format,
    load_jsonl,
    load_parquet_samples,
)
from cofe.teacher_api import (
    TeacherAPIConfig,
    TeacherAPIClient,
    TeacherLogprobCache,
    _canonical_request_key,
    _post_chat_completion,
    _build_messages,
    _extract_prompt_logprobs,
    TeacherAPIError,
)

log = logging.getLogger("build_teacher_logprobs")

def _extract_question_text(messages: list[dict]) -> str:
    out: list[str] = []
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if not user_msgs:
        return ""
    content = user_msgs[-1].get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                t = p.get("text", "")
                if t:
                    out.append(t)
    return "\n".join(out).strip()

def _sample_to_record(sample: DualBranchSample) -> tuple[str, str, str]:
    return (
        sample.image_path,
        _extract_question_text(sample.messages),
        sample.response,
    )

def _response_token_ids(text: str, tokenizer) -> list[int]:
    if tokenizer is None:
        return []
    try:
        enc = tokenizer(text, add_special_tokens=False)
        return list(enc["input_ids"])
    except Exception:
        return []

def _response_logprob_slice(
    full_logprobs: list[float],
    full_token_strings: list[str],
    response_text: str,
) -> list[float]:
    if not full_logprobs or not response_text:
        return []

    for k in range(min(len(full_token_strings), 64), 1, -1):
        decoded = "".join(full_token_strings[-k:]).strip()
        if decoded and response_text.strip().startswith(decoded):
            return list(full_logprobs[-k:])

    n_guess = min(len(full_logprobs), max(1, len(response_text) // 2))
    log.warning(
        "[build_teacher_logprobs] could not slice assistant turn for "
        "response=%r; falling back to last %d positions",
        response_text[:80], n_guess,
    )
    return list(full_logprobs[-n_guess:])

def _fetch_one(
    client: TeacherAPIClient,
    *,
    question_text: str,
    response_text: str,
    image_paths: list[str],
    student_tokenizer,
) -> dict | None:
    cfg = client.cfg
    key = _canonical_request_key(question_text, image_paths, response_text, cfg)
    cached = client.cache.get(key)
    if cached is not None:
        logprobs = cached
        token_ids = _response_token_ids(response_text, student_tokenizer)
        return {
            "image_path": image_paths[0] if image_paths else "",
            "question_text": question_text,
            "response_text": response_text,
            "response_token_ids": pa.array(
                [token_ids], type=pa.list_(pa.int32())
            ),
            "response_token_logprobs": pa.array(
                [logprobs], type=pa.list_(pa.float32())
            ),
            "key": key,
        }

    api_messages, _ = _build_messages(question_text, image_paths, response_text)
    try:
        payload = _post_chat_completion(api_messages, cfg)
    except TeacherAPIError as e:
        log.warning("[build_teacher_logprobs] API error: %s", e)
        return None
    except Exception as e:
        log.warning("[build_teacher_logprobs] unexpected API error: %s", e)
        return None

    c0 = payload.get("choices", [{}])[0]
    pl = c0.get("prompt_logprobs") or []
    lp = c0.get("logprobs") or {}
    if isinstance(lp, dict):
        cont = lp.get("content") or []
    else:
        cont = []
    positions_logprob: list[float] = []
    positions_token: list[str] = []
    if isinstance(pl, list) and pl and isinstance(pl[0], dict) and "top_logprobs" in pl[0]:
        for entry in pl:
            top = entry.get("top_logprobs") or []
            if not top:
                positions_logprob.append(float("-inf"))
                positions_token.append("")
                continue
            top_sorted = sorted(
                top, key=lambda t: t.get("logprob", float("-inf")), reverse=True
            )
            best = top_sorted[0]
            positions_logprob.append(float(best.get("logprob", float("-inf"))))
            positions_token.append(str(best.get("token", "")))
    elif isinstance(pl, list) and pl and isinstance(pl[0], dict):
        for entry in pl:
            positions_logprob.append(float(entry.get("logprob", float("-inf"))))
            positions_token.append(str(entry.get("token", "")))
    elif isinstance(pl, list) and pl and isinstance(pl[0], (int, float)):
        positions_logprob = [float(x) for x in pl]
    elif cont and isinstance(cont, list):
        for entry in cont:
            positions_logprob.append(float(entry.get("logprob", float("-inf"))))
            positions_token.append(str(entry.get("token", "")))
    else:
        log.warning(
            "[build_teacher_logprobs] payload has no recognisable "
            "prompt_logprobs; skipping"
        )
        return None

    if not positions_logprob:
        return None

    sliced = _response_logprob_slice(
        positions_logprob, positions_token, response_text
    )
    if not sliced:
        return None

    raw_payload_for_cache = {
        "sliced_length": len(sliced),
        "full_length": len(positions_logprob),
    }
    client.cache.put(key, sliced, raw_payload_for_cache)

    token_ids = _response_token_ids(response_text, student_tokenizer)
    return {
        "image_path": image_paths[0] if image_paths else "",
        "question_text": question_text,
        "response_text": response_text,
        "response_token_ids": pa.array([token_ids], type=pa.list_(pa.int32())),
        "response_token_logprobs": pa.array([sliced], type=pa.list_(pa.float32())),
        "key": key,
    }

def _iter_samples(args, image_cache_dir: str):
    for entry in args.data_path:
        fmt = detect_data_format(entry)
        if fmt == "jsonl":
            for s in load_jsonl(entry):
                yield s
        elif fmt == "parquet":
            instruction = args.docvqa_instruction or DEFAULT_DOCVQA_INSTRUCTION
            for s in load_parquet_samples(
                parquet_paths=[entry],
                cache_dir=image_cache_dir,
                instruction=instruction,
                expand_per_answer=(not args.no_expand_per_answer),
            ):
                yield s
        else:
            raise ValueError(f"Unknown data format {fmt!r} for {entry!r}")

_PARQUET_SCHEMA = pa.schema([
    ("image_path", pa.string()),
    ("question_text", pa.string()),
    ("response_text", pa.string()),
    ("response_token_ids", pa.list_(pa.int32())),
    ("response_token_logprobs", pa.list_(pa.float32())),
    ("key", pa.string()),
])

def _append_to_parquet(out_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist([{k: r.get(k, None) for k in _PARQUET_SCHEMA.names} for r in rows], schema=_PARQUET_SCHEMA)
    if out_path.exists() and out_path.stat().st_size > 0:
        existing = pq.read_table(out_path, schema=_PARQUET_SCHEMA)
        merged = pa.concat_tables([existing, table], promote_options="default")
        pq.write_table(merged, out_path, compression="zstd")
    else:
        pq.write_table(table, out_path, compression="zstd")

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-compute per-answer-token teacher log-probabilities for "
            "every training sample, and persist them to a single "
            "parquet file."
        )
    )
    parser.add_argument(
        "--student_init", required=False, default=None,
        help="Optional path to the v2-warmup checkpoint. Only used so "
             "the script can load the *student* tokenizer for accurate "
             "response_token_ids. If absent, token_ids will be empty.",
    )
    parser.add_argument(
        "--data_path", required=False, nargs="+", default=None,
        help="One or more data paths (jsonl / parquet / glob / dir), "
             "identical to the format used by finetuning.py.",
    )
    parser.add_argument(
        "--image_cache_dir", required=False, default=None,
        help="PNG cache dir (must match the one used by finetuning.py "
             "so the image_path keys are identical).",
    )
    parser.add_argument(
        "--output_dir", required=False, default=None,
        help="Where to write teacher_logprobs.parquet and "
             "failed.jsonl. Created if missing.",
    )
    parser.add_argument(
        "--docvqa_instruction", default=None,
        help="Override the DocVQA instruction; defaults to "
             "DEFAULT_DOCVQA_INSTRUCTION in train.common.",
    )
    parser.add_argument(
        "--no_expand_per_answer", action="store_true",
        help="Pass-through to load_parquet_samples; emits one sample "
             "per (Q, A[]-joined) row instead of one per accepted answer.",
    )
    parser.add_argument(
        "--max_train_samples", type=int, default=None,
        help="Optional upper bound on processed samples. Useful for "
             "smoke runs.",
    )
    parser.add_argument(
        "--teacher_api_base", default=None,
        help="OpenAI-compatible teacher endpoint base URL.",
    )
    parser.add_argument(
        "--teacher_api_model", default=None,
        help="Model name served at the teacher endpoint.",
    )
    parser.add_argument(
        "--teacher_api_key", default=None,
        help="Bearer token; falls back to OPENAI_API_KEY env var.",
    )
    parser.add_argument(
        "--teacher_timeout_s", type=float, default=60.0,
    )
    parser.add_argument(
        "--teacher_max_inflight", type=int, default=16,
        help="Concurrent in-flight teacher requests.",
    )
    parser.add_argument(
        "--teacher_top_logprobs_k", type=int, default=20,
    )
    parser.add_argument(
        "--teacher_logprob_floor", type=float, default=1e-6,
    )
    parser.add_argument(
        "--teacher_cache_dir", default=None,
        help="If set, the per-(q, r, image) HTTP cache is reused between "
             "runs. Defaults to <output_dir>/_teacher_logprob_cache.",
    )
    parser.add_argument(
        "--shard_rows", type=int, default=2000,
        help="Flush to parquet every N processed samples.",
    )

    add_config_args(parser)

    args = parse_with_config(parser, default_config='configs/config.yaml', section="teacher_logprobs")

    require_paths(args, ['data_path', 'image_cache_dir', 'output_dir'])
    logging.basicConfig(
        level=os.environ.get("BUILD_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "teacher_logprobs.parquet"
    failed_path = out_dir / "failed.jsonl"

    cache_dir = (
        args.teacher_cache_dir
        if args.teacher_cache_dir
        else str(out_dir / "_teacher_logprob_cache")
    )

    tokenizer = None
    if args.student_init:
        try:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(args.student_init)
            tokenizer = getattr(proc, "tokenizer", proc)
            log.info(
                "[build_teacher_logprobs] loaded student tokenizer "
                "from %s", args.student_init,
            )
        except Exception as e:
            log.warning(
                "[build_teacher_logprobs] could not load student "
                "tokenizer from %s (%s); response_token_ids will be "
                "empty.", args.student_init, e,
            )

    cfg = TeacherAPIConfig(
        base_url=args.teacher_api_base,
        model=args.teacher_api_model,
        api_key=args.teacher_api_key,
        timeout_s=args.teacher_timeout_s,
        max_inflight=args.teacher_max_inflight,
        top_logprobs_k=args.teacher_top_logprobs_k,
        logprob_floor=args.teacher_logprob_floor,
    )
    client = TeacherAPIClient(cfg, cache=TeacherLogprobCache(cache_dir))
    log.info(
        "[build_teacher_logprobs] teacher ready: %s @ %s, inflight=%d, "
        "cache=%s", cfg.model, cfg.base_url, cfg.max_inflight, cache_dir,
    )

    pending: list[DualBranchSample] = []
    buffered: list[dict] = []
    n_processed = 0
    n_failed = 0
    t0 = time.time()

    def _flush():
        nonlocal buffered
        if not buffered:
            return
        _append_to_parquet(out_parquet, buffered)
        log.info(
            "[build_teacher_logprobs] flushed %d rows → %s (total rows "
            "processed ≈ %d)", len(buffered), out_parquet, n_processed,
        )
        buffered = []

    def _submit(samples):
        nonlocal n_processed, n_failed, buffered
        with ThreadPoolExecutor(max_workers=cfg.max_inflight) as ex:
            futs = []
            for s in samples:
                ip = s.image_path
                q = _extract_question_text(s.messages)
                r = s.response
                image_paths = [ip] if ip else []
                futs.append(
                    ex.submit(
                        _fetch_one,
                        client,
                        question_text=q,
                        response_text=r,
                        image_paths=image_paths,
                        student_tokenizer=tokenizer,
                    )
                )
            for fut, s in zip(futs, samples):
                ip = s.image_path
                q = _extract_question_text(s.messages)
                r = s.response
                try:
                    rec = fut.result()
                except Exception as e:
                    rec = None
                    err = repr(e)
                else:
                    err = None if rec is not None else "no logprob extracted"
                if rec is None:
                    n_failed += 1
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "image_path": ip,
                            "question_text": q[:512],
                            "response_text": r[:512],
                            "error": err,
                        }, ensure_ascii=False) + "\n")
                else:
                    buffered.append(rec)
                    n_processed += 1
                if len(buffered) >= args.shard_rows:
                    _flush()

    BATCH = max(args.teacher_max_inflight * 4, 64)
    iterator = _iter_samples(args, image_cache_dir=args.image_cache_dir)
    for sample in iterator:
        pending.append(sample)
        if len(pending) >= BATCH:
            _submit(pending)
            pending = []
            if args.max_train_samples and n_processed >= args.max_train_samples:
                break
    if pending and (not args.max_train_samples or n_processed < args.max_train_samples):
        _submit(pending)
    _flush()

    stats = client.stats()
    dt = time.time() - t0
    log.info(
        "[build_teacher_logprobs] DONE: processed=%d failed=%d api_ok=%d "
        "api_fail=%d elapsed=%.1fs output=%s",
        n_processed, n_failed, stats["ok"], stats["fail"], dt, out_parquet,
    )

    print(f"[build_teacher_logprobs] wrote {n_processed} rows to {out_parquet}")
    if n_failed:
        print(
            f"[build_teacher_logprobs] {n_failed} failures logged to "
            f"{failed_path}"
        )

if __name__ == "__main__":
    main()
