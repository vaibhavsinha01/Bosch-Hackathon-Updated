"""Groq and Gemini over plain HTTP (standard library only), with fallback.

`complete(system, prompt_or_messages)` tries the providers in LLM_ORDER (default groq,gemini)
and returns (text, "provider:model"). Keys come from the environment or a .env file; they are
never printed or logged. `python -m logpulse.llm --check` makes one tiny call per provider.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT = 25.0
GEMINI_TIMEOUT = 60.0  # Gemini is the slower backup; Groq answers in about a second
LAST_ERRORS: list[str] = []  # models skipped on the last complete() call, for --check


class LLMUnavailable(RuntimeError):
    """No provider produced an answer (no key, network error, or every model refused)."""


def _load_env() -> None:
    for p in (Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"):
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_env()


def _models(var: str, default: str) -> list[str]:
    return [m.strip() for m in os.environ.get(var, default).split(",") if m.strip()]


class HTTPError(Exception):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


def _post(url: str, headers: dict, body: dict | None, timeout: float = TIMEOUT) -> dict:
    """POST body as JSON; body=None makes it a GET."""
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "logpulse/1.0 (+python)",
                                  "Accept": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise HTTPError(e.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise ConnectionError("timeout" if isinstance(reason, TimeoutError) or "timed out" in str(reason)
                              else f"{type(e).__name__}: {str(reason)[:50]}") from None


def _groq(system: str, msgs: list[dict], max_tokens: int, model: str, key: str) -> str:
    r = _post("https://api.groq.com/openai/v1/chat/completions", {"Authorization": f"Bearer {key}"},
              {"model": model, "temperature": 0.2, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system}, *msgs]})
    return r["choices"][0]["message"]["content"] or ""


def _gemini(system: str, msgs: list[dict], max_tokens: int, model: str, key: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                          "parts": [{"text": m["content"]}]} for m in msgs],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens + 400,
                                 "thinkingConfig": {"thinkingLevel": "low"}}}  # less "thinking" = much faster
    try:
        r = _post(url, {"x-goog-api-key": key}, body, GEMINI_TIMEOUT)
    except HTTPError as e:
        if e.status != 400:
            raise
        del body["generationConfig"]["thinkingConfig"]  # this model does not take that setting
        r = _post(url, {"x-goog-api-key": key}, body, GEMINI_TIMEOUT)
    parts = r["candidates"][0]["content"].get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


# ---- model discovery: ask the provider what it serves now, so retired model names never break us
_SKIP = re.compile(r"whisper|tts|guard|embed|orpheus|compound|image|live|audio|robotics|computer|vision|"
                   r"transcribe|imagen|veo|prompt", re.I)
_GROQ_PREF = ("gpt-oss-120b", "llama-3.3-70b", "kimi", "qwen", "gpt-oss-20b", "llama")


def _groq_models(key: str) -> list[str]:
    data = _post("https://api.groq.com/openai/v1/models", {"Authorization": f"Bearer {key}"}, None)["data"]
    ids = [m["id"] for m in data if m.get("active", True) and not _SKIP.search(m["id"])]
    rank = lambda i: next((n for n, p in enumerate(_GROQ_PREF) if p in i), len(_GROQ_PREF))  # noqa: E731
    return sorted(ids, key=lambda i: (rank(i), i))


def _gemini_models(key: str) -> list[str]:
    data = _post("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                 {"x-goog-api-key": key}, None).get("models", [])
    names = [m["name"].removeprefix("models/") for m in data
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    names = [n for n in names if re.fullmatch(r"gemini-[\d.]+-flash(-lite)?", n)]  # stable flash family only

    def rank(n: str):
        v = tuple(-int(x) for x in re.findall(r"\d+", n))
        return ("lite" in n, v)  # full flash before lite, newest first

    return sorted(names, key=rank)


DISCOVER = {"groq": _groq_models, "gemini": _gemini_models}
_FOUND: dict[str, list[str]] = {}


def candidates(name: str) -> list[str]:
    """Models to try: GROQ_MODELS / GEMINI_MODELS (or the built-in picks) first, then the provider's live list."""
    _, key_var, models_var, default = PROVIDERS[name]
    if os.environ.get(models_var):
        return _models(models_var, default)
    if name not in _FOUND:
        try:
            _FOUND[name] = DISCOVER[name](os.environ[key_var])[:4] if name in DISCOVER else []
        except (HTTPError, ConnectionError, KeyError, ValueError):
            _FOUND[name] = []
    first = _models(models_var, default)  # your pick first; the live list is the fallback if it is retired
    return first + [m for m in _FOUND[name] if m not in first]


# name -> (call, key env var, models env var, default models)
PROVIDERS = {
    "groq": (_groq, "GROQ_API_KEY", "GROQ_MODELS", "qwen/qwen3.8-27b"),
    "gemini": (_gemini, "GEMINI_API_KEY", "GEMINI_MODELS", "gemini-3.8-flash"),
}


def providers() -> list[str]:
    order = [p.strip() for p in os.environ.get("LLM_ORDER", "groq,gemini").split(",")]
    return [p for p in order if p in PROVIDERS and os.environ.get(PROVIDERS[p][1])]


def available() -> bool:
    return bool(providers())


def complete(system: str, prompt: str | list[dict], max_tokens: int = 600) -> tuple[str, str]:
    """-> (text, "provider:model"). Raises LLMUnavailable when nothing answers."""
    msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    errors = LAST_ERRORS
    errors.clear()
    for name in providers():
        call, key_var, models_var, default = PROVIDERS[name]
        slow = False
        for model in candidates(name):
            if slow:
                break  # a timeout means the provider is slow or unreachable, not that the model name is wrong
            for attempt in (0, 1):
                try:
                    text = call(system, msgs, max_tokens, model, os.environ[key_var]).strip()
                except HTTPError as e:
                    code = e.status
                    errors.append(f"{name}:{model} HTTP {code}")
                    if code in (429, 500, 502, 503) and attempt == 0:
                        time.sleep(1.5)
                        continue
                    break  # 4xx (bad model name, no access): try the next model
                except (ConnectionError, KeyError, IndexError, ValueError) as e:
                    errors.append(f"{name}:{model} {e}" if isinstance(e, ConnectionError) else f"{name}:{model} {type(e).__name__}")
                    slow = "timeout" in str(e)
                    break
                if text:
                    return text, f"{name}:{model}"
                errors.append(f"{name}:{model} empty")
                break
    raise LLMUnavailable("; ".join(errors) or "no GROQ_API_KEY or GEMINI_API_KEY set")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    names = [p for p in PROVIDERS if os.environ.get(PROVIDERS[p][1])]
    print("keys found for:", ", ".join(names) or "none")
    for name in names:
        saved = os.environ.get("LLM_ORDER")
        os.environ["LLM_ORDER"] = name
        t0 = time.time()
        try:
            text, label = complete("Reply with the single word: ok", "ping", max_tokens=200)
            skipped = f" | skipped: {'; '.join(LAST_ERRORS)}" if LAST_ERRORS else ""
            print(f"{name}: OK via {label} ({time.time() - t0:.1f}s) -> {text[:40]!r}{skipped}")
        except LLMUnavailable as e:
            print(f"{name}: FAILED ({e})")
        finally:
            if saved is None:
                os.environ.pop("LLM_ORDER", None)
            else:
                os.environ["LLM_ORDER"] = saved


if __name__ == "__main__":
    main()
