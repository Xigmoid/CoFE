"""Remote "teacher" via an OpenAI-compatible HTTP API.

Why this exists
===============
Stage-2 (LLM-only SFT) needs a *teacher* signal to anchor the student
against catastrophic forgetting.  Instead of instantiating a second copy
of the teacher model on-device (expensive in memory and time), the
trainer queries an OpenAI-compatible chat-completion service that
exposes the teacher model.  The endpoint and model name are *not*
hardcoded anywhere — set them in the ``teacher:`` section of
``configs/config.yaml``.

The two functions the trainer cares about:

``TeacherAPIClient.get_teacher_logprobs(question_text, image_paths,
response_text) -> list[float]``

returns, for each token of the assistant ``response_text``, the
log-probability that the remote teacher assigns to that exact token
given the supplied question (with the page images attached as multimodal
``image_url`` entries, as for any OpenAI vision endpoint).

``prefetch_teacher_logprobs(client, items, key_extractor)``

pre-warms the on-disk cache concurrently before training starts.

Everything goes through an on-disk :class:`TeacherLogprobCache` so that
multiple training epochs -- and ad-hoc eval runs -- never re-call the API
for a (question, response) pair they have already seen.

Important caveats
=================
* ``top_logprobs`` returned by OpenAI-style APIs is **a dictionary of
  {token_string: logprob}** for each generated / prompted position, not
  per-token-id log-probs over the full vocabulary.  We approximate the
  teacher distribution by ``p(t) = exp(logprob[token_string])`` when the
  answer token string appears in the top-k list, and ``p(t) = 0``
  otherwise.  When ``p(t)=0`` the contribution to the KL is ``-log(0)``
  which we clamp to a configurable floor (``logprob_floor``).  This is a
  **non-trivial approximation** for low-temperature decoders; do *not*
  treat it as an exact KL.
* The teacher's vocabulary / tokeniser may differ from the student's.
  We never rely on per-token-id alignment; we align by *character-level*
  decoding of the API-returned token strings.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("cofe.teacher_api")


class TeacherAPIError(RuntimeError):
    """Raised when the remote teacher request ultimately fails."""


@dataclass
class TeacherAPIConfig:
    """Connection + sampling parameters for the remote teacher.

    ``base_url`` / ``model_name`` must be provided via
    ``configs/config.yaml`` (``teacher:`` section) — no endpoint is
    hardcoded anywhere in the code.
    """

    base_url: str = ""
    model: str = ""
    api_key: str | None = None
    timeout_s: float = 60.0
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    max_inflight: int = 4
    top_logprobs_k: int = 20
    logprob_floor: float = 1e-6
    request_delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError(
                "TeacherAPIConfig.base_url is empty — set the "
                "`teacher.base_url` entry in configs/config.yaml."
            )
        if not self.model:
            raise ValueError(
                "TeacherAPIConfig.model is empty — set the "
                "`teacher.model_name` entry in configs/config.yaml."
            )


# ---------------------------------------------------------------------------
# Low-level HTTP helpers (stdlib only)
# ---------------------------------------------------------------------------
def _b64_image(path: str, mime: str = "image/png") -> str:
    """Encode a local image file as a ``data:`` URL."""
    with open(path, "rb") as fh:
        data = base64.b64encode(fh.read()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _http_post_json(url: str, body: dict, headers: dict, timeout_s: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_with_retries(url: str, body: dict, headers: dict, cfg: TeacherAPIConfig) -> dict:
    last_exc: Exception | None = None
    for attempt in range(max(1, cfg.max_retries)):
        try:
            return _http_post_json(url, body, headers, cfg.timeout_s)
        except TeacherAPIError:
            raise
        except Exception as e:  # network / HTTP errors -> retry
            last_exc = e
            wait = cfg.retry_backoff_s * (2 ** attempt)
            log.warning(
                "[teacher_api] request failed (attempt %d/%d): %s; "
                "retrying in %.1fs",
                attempt + 1, cfg.max_retries, e, wait,
            )
            time.sleep(wait)
    raise TeacherAPIError(f"teacher request failed after {cfg.max_retries} attempts: {last_exc!r}")


# ---------------------------------------------------------------------------
# On-disk cache
# ---------------------------------------------------------------------------
class TeacherLogprobCache:
    """JSON-file cache mapping request keys to response log-prob lists."""

    def __init__(self, dirpath: str | Path):
        self.dir = Path(dirpath)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> list[float] | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            with p.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            log.warning("[teacher_api] corrupt cache entry %s (%s)", p, e)
            return None
        logprobs = data.get("logprobs") if isinstance(data, dict) else data
        return list(logprobs) if logprobs is not None else None

    def put(self, key: str, logprobs: list[float], raw: Any = None) -> None:
        with self._lock:
            tmp = self._path(key).with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump({"logprobs": list(logprobs), "raw": raw}, fh)
            tmp.replace(self._path(key))


# ---------------------------------------------------------------------------
# Request construction / parsing
# ---------------------------------------------------------------------------
def _build_messages(
    question_text: str,
    image_paths: list[str],
    response_text: str,
) -> tuple[list[dict], dict]:
    """Build (1) the messages sent to the API and (2) the assistant turn
    appended for ``prompt_logprobs`` alignment.

    Returns ``(api_messages, assistant_turn)``.  The assistant turn is
    appended to the request so its tokens become part of the *prompt*;
    the per-position log-probs of that tail are exactly the teacher's
    log-probs for ``response_text``.
    """
    content: list[dict] = []
    for p in image_paths or []:
        try:
            content.append(
                {"type": "image_url", "image_url": {"url": _b64_image(p)}}
            )
        except Exception as e:
            log.warning("[teacher_api] could not encode image %s (%s)", p, e)
    if question_text:
        content.append({"type": "text", "text": question_text})
    if not content:
        content.append({"type": "text", "text": "answer:"})

    user_turn = {"role": "user", "content": content}
    assistant_turn = {"role": "assistant", "content": [{"type": "text", "text": response_text}]}
    api_messages = [user_turn, assistant_turn]
    return api_messages, assistant_turn


def _canonical_request_key(
    question_text: str,
    image_paths: list[str],
    response_text: str,
    cfg: TeacherAPIConfig,
) -> str:
    payload = json.dumps(
        {
            "base_url": cfg.base_url,
            "model": cfg.model,
            "images": sorted(image_paths or []),
            "question": question_text,
            "response": response_text,
            "top_logprobs_k": cfg.top_logprobs_k,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _post_chat_completion(api_messages: list[dict], cfg: TeacherAPIConfig) -> dict:
    """POST one ``/v1/chat/completions`` request with ``prompt_logprobs``."""
    api_key = cfg.api_key or os.environ.get("TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body = {
        "model": cfg.model,
        "messages": api_messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": cfg.top_logprobs_k,
        "prompt_logprobs": True,
    }
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    return _post_with_retries(url, body, headers, cfg)


def _extract_prompt_logprobs(payload: dict, floor: float) -> tuple[list[float], list[str]]:
    """Extract per-position ``(logprobs, token_strings)`` from a
    chat-completions response that includes ``prompt_logprobs``.

    Handles the placement variants seen across servers:

    * ``choices[0].prompt_logprobs[i]`` with a ``top_logprobs`` list
      (vLLM-style entries) -- the top entry is taken as the realised token;
    * ``choices[0].prompt_logprobs[i]`` with a scalar ``logprob`` field;
    * ``choices[0].prompt_logprobs`` as a plain list of floats;
    * legacy ``choices[0].logprobs.content[i]``.
    """
    def _clamp(v: float) -> float:
        return floor if v < floor else v

    c0 = (payload.get("choices") or [{}])[0]
    pl = c0.get("prompt_logprobs") or []
    lp = c0.get("logprobs") or {}
    cont = lp.get("content") or [] if isinstance(lp, dict) else []

    positions_logprob: list[float] = []
    positions_token: list[str] = []

    if isinstance(pl, list) and pl and isinstance(pl[0], dict) and "top_logprobs" in pl[0]:
        for entry in pl:
            top = entry.get("top_logprobs") or []
            if not top:
                positions_logprob.append(_clamp(float("-inf")))
                positions_token.append("")
                continue
            best = max(top, key=lambda t: t.get("logprob", float("-inf")))
            positions_logprob.append(_clamp(float(best.get("logprob", float("-inf")))))
            positions_token.append(str(best.get("token", "")))
    elif isinstance(pl, list) and pl and isinstance(pl[0], dict):
        for entry in pl:
            positions_logprob.append(_clamp(float(entry.get("logprob", float("-inf")))))
            positions_token.append(str(entry.get("token", "")))
    elif isinstance(pl, list) and pl and isinstance(pl[0], (int, float)):
        positions_logprob = [_clamp(float(x)) for x in pl]
    elif cont and isinstance(cont, list):
        for entry in cont:
            positions_logprob.append(_clamp(float(entry.get("logprob", float("-inf")))))
            positions_token.append(str(entry.get("token", "")))
    else:
        raise TeacherAPIError("payload has no recognisable prompt_logprobs")

    return positions_logprob, positions_token


def _slice_response_logprobs(
    positions_logprob: list[float],
    positions_token: list[str],
    response_text: str,
) -> list[float]:
    """Char-align the tail of the prompt log-probs to ``response_text``."""
    if not positions_logprob or not response_text:
        return []
    for k in range(min(len(positions_token), 256), 1, -1):
        decoded = "".join(positions_token[-k:]).strip()
        if decoded and response_text.strip().startswith(decoded):
            return list(positions_logprob[-k:])
    n_guess = min(len(positions_logprob), max(1, len(response_text) // 2))
    log.warning(
        "[teacher_api] could not slice assistant turn for response=%r; "
        "falling back to last %d positions",
        response_text[:80], n_guess,
    )
    return list(positions_logprob[-n_guess:])


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class TeacherAPIClient:
    """Cached client for per-response teacher log-probs."""

    def __init__(self, cfg: TeacherAPIConfig, cache: TeacherLogprobCache | None = None):
        self.cfg = cfg
        self.cache = cache or TeacherLogprobCache(
            Path(os.environ.get("COFE_TEACHER_CACHE", ".teacher_logprob_cache"))
        )
        self._lock = threading.Lock()
        self._last_request_ts = 0.0
        self._stats = {"ok": 0, "fail": 0, "cache_hits": 0, "requests": 0}

    # -- public API ---------------------------------------------------------
    def stats(self) -> dict:
        return dict(self._stats)

    def get_teacher_logprobs(
        self,
        question_text: str,
        image_paths: list[str],
        response_text: str,
    ) -> list[float]:
        key = _canonical_request_key(question_text, image_paths, response_text, self.cfg)
        cached = self.cache.get(key)
        if cached is not None:
            with self._lock:
                self._stats["cache_hits"] += 1
            return cached
        try:
            logprobs = self._call_once(question_text, image_paths, response_text)
        except Exception as e:
            log.warning("[teacher_api] get_teacher_logprobs failed: %s", e)
            with self._lock:
                self._stats["fail"] += 1
            return []
        self.cache.put(
            key,
            logprobs,
            {"sliced_length": len(logprobs)},
        )
        return logprobs

    # -- internals ----------------------------------------------------------
    def _throttle(self) -> None:
        delay = self.cfg.request_delay_s
        if delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._last_request_ts + delay - now
            self._last_request_ts = max(self._last_request_ts, now)
        if wait > 0:
            time.sleep(wait)

    def _call_once(
        self,
        question_text: str,
        image_paths: list[str],
        response_text: str,
    ) -> list[float]:
        self._throttle()
        api_messages, _ = _build_messages(question_text, image_paths, response_text)
        payload = _post_chat_completion(api_messages, self.cfg)
        positions_logprob, positions_token = _extract_prompt_logprobs(
            payload, self.cfg.logprob_floor
        )
        sliced = _slice_response_logprobs(positions_logprob, positions_token, response_text)
        with self._lock:
            self._stats["ok"] += 1
            self._stats["requests"] += 1
        return sliced


def prefetch_teacher_logprobs(client: TeacherAPIClient, items: list, key_extractor) -> dict:
    """Pre-warm the cache for ``items`` concurrently.

    ``items`` is a list of objects (e.g. one per ``DualBranchSample``);
    ``key_extractor(item)`` returns ``(question_text, image_paths,
    response_text)``.  Cache hits are no-ops, so this is safe to call at
    the start of every epoch.
    """
    pending = []
    for item in items:
        question_text, image_paths, response_text = key_extractor(item)
        key = _canonical_request_key(question_text, image_paths, response_text, client.cfg)
        if client.cache.get(key) is None:
            pending.append((question_text, image_paths, response_text))
    log.info(
        "[teacher_api] prefetch: %d items, %d cache misses",
        len(items), len(pending),
    )

    def _work(triple):
        q, imgs, r = triple
        return client.get_teacher_logprobs(q, imgs, r)

    with ThreadPoolExecutor(max_workers=max(1, client.cfg.max_inflight)) as ex:
        futures = [ex.submit(_work, t) for t in pending]
        for _ in as_completed(futures):
            _.result()

    stats = client.stats()
    log.info(
        "[teacher_api] prefetch done: ok=%d fail=%d cached=%d",
        stats["ok"], stats["fail"], stats["cache_hits"],
    )
    return stats
