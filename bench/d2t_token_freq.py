#!/usr/bin/env python3
import argparse
import json
import os
import sys
import urllib.request
from collections import Counter
from pathlib import Path

CHUNK = 100_000


def extract_texts(obj):
    msg = obj.get("message")
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        return []
    content = msg.get("content")
    if isinstance(content, str):
        return [content] if content else []
    out = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                t = item.get("text")
                if t:
                    out.append(t)
            elif item.get("type") == "thinking":
                t = item.get("thinking")
                if t:
                    out.append(t)
    return out


def tokenize(url, key, text):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    body = json.dumps({"content": text, "add_special": False}).encode()
    req = urllib.request.Request(url + "/tokenize", body, headers)
    return json.load(urllib.request.urlopen(req, timeout=300))["tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="?", default=os.path.expanduser("~/.pi/agent/sessions"))
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:18000")
    ap.add_argument("out")
    ap.add_argument("--max-files", type=int, default=0)
    args = ap.parse_args()

    key = os.environ.get("KEY", "")
    files = sorted(Path(args.sessions).rglob("*.jsonl"))
    if args.max_files:
        files = files[: args.max_files]

    counts = Counter()
    done = 0
    for path in files:
        texts = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                texts.extend(extract_texts(obj))
        if not texts:
            continue
        joined = "\n".join(texts)
        for i in range(0, len(joined), CHUNK):
            try:
                counts.update(tokenize(args.url, key, joined[i:i + CHUNK]))
            except Exception as e:
                print(f"tokenize failed for {path}: {e}", file=sys.stderr)
                sys.exit(1)
        done += 1
        if done % 50 == 0:
            print(f"files={done} tokens={sum(counts.values())}", flush=True)

    total = sum(counts.values())
    payload = {"total": total, "counts": {str(k): v for k, v in sorted(counts.items())}}
    with open(args.out, "w") as f:
        json.dump(payload, f)

    print(f"files={done} total_tokens={total} distinct={len(counts)}")
    top = counts.most_common(10)
    for tid, n in top:
        print(f"  {tid}: {n}")


if __name__ == "__main__":
    main()