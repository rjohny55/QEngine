#!/usr/bin/env python3
"""Verify QEngine chat, streaming and repeated requests on the native Qwen4 build."""
import json
import re
import time
import urllib.request


BASE = "http://127.0.0.1:8080"
PROMPTS = (
    ("arithmetic", "What is 17 times 19? Answer with the number only.", r"\b323\b"),
    ("translation", "Translate 'доброе утро' into English. Give just the translation.", r"good morning"),
    ("code", "In Python, what is the value of len([2, 4, 6, 8])? Answer with the number only.", r"\b4\b"),
)


def request(path, payload=None):
    if payload is None:
        return urllib.request.urlopen(BASE + path, timeout=30)
    req = urllib.request.Request(
        BASE + path, json.dumps(payload).encode(), {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=120)


def stream_chat(model, prompt, max_tokens=64):
    args = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    start = time.monotonic()
    first = None
    content = []
    usage = {}
    with request("/v1/chat/completions", args) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            row = json.loads(line[5:])
            if row.get("error"):
                raise RuntimeError(row["error"])
            if row.get("usage"):
                usage = row["usage"]
            for choice in row.get("choices", []):
                delta = choice.get("delta", {})
                fragment = delta.get("content") or ""
                if fragment:
                    if first is None:
                        first = time.monotonic()
                    content.append(fragment)
    elapsed = time.monotonic() - start
    tokens = usage.get("completion_tokens", 0)
    return {"text": "".join(content), "ttft_s": None if first is None else first - start,
            "elapsed_s": elapsed, "usage": usage,
            "decode_tok_s": (tokens - 1) / (time.monotonic() - first) if first is not None and tokens > 1 else None}


def main():
    with request("/v1/models") as response:
        model = json.load(response)["data"][0]["id"]
    assert model == "qwen4-35b-a3b-qengine", model
    failures = []
    for label, prompt, expected in PROMPTS:
        row = stream_chat(model, prompt)
        row.update(case=label, matches=bool(re.search(expected, row["text"], re.I)))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not row["matches"]:
            failures.append(label)
    row = stream_chat(model, PROMPTS[0][1])
    row.update(case="repeat_arithmetic", matches=bool(re.search(PROMPTS[0][2], row["text"])))
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if not row["matches"]:
        failures.append("repeat_arithmetic")
    if failures:
        raise SystemExit(f"unexpected answers: {', '.join(failures)}")


if __name__ == "__main__":
    main()
