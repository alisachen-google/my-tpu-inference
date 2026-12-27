"""Static P/D workload. Only non-content measurements and comparison hashes leave the client."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import random
import re
import time
import urllib.request

REV = "3101c7d5072418e28b9008a6636bde82a006892c"
SHA = {"train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
       "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"}
LONG_LIMIT = 8192
PAIRS = 21900
ASK = [7, PAIRS // 6, PAIRS // 3, PAIRS // 2, 2 * PAIRS // 3, PAIRS - 3]
TIMING = time.monotonic


def emit(**fields):
    print("PDBENCH " + json.dumps(fields, separators=(",", ":")), flush=True)


def rows(split):
    path = f"https://raw.githubusercontent.com/openai/grade-school-math/{REV}/grade_school_math/data/{split}.jsonl"
    with urllib.request.urlopen(path, timeout=120) as src:
        payload = src.read()
    if hashlib.sha256(payload).hexdigest() != SHA[split]:
        raise ValueError("dataset hash mismatch")
    return [json.loads(item) for item in payload.splitlines() if item]


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def normalize(x):
    return x.replace(",", "").replace("$", "").rstrip(".")


def gsm8k(train, test):
    def ask(d):
        return "Question: " + d["question"] + "\nEnd your response with the answer on the last line, formatted as: #### [number]\nAnswer:"
    shots = "\n\n".join(ask(d) + " " + d["answer"] for d in train[:5])
    return [(shots + "\n\n" + ask(d), normalize(d["answer"].split("#### ")[-1]), 8192)
            for d in test]


def long_input(i, r):
    rng = random.Random(1000 + i)
    values = [rng.randrange(100000) for _ in range(PAIRS)]
    body = " ".join("item%d=%d" % (k, v) for k, v in enumerate(values))
    for rr in range(r):
        g = random.Random(500000 + 1000 * rr + i)
        body += " Appendix %d: " % rr + " ".join(
            "extra%d_%d=%d" % (rr, k, g.randrange(100000)) for k in range(100))
    q = " Question: list the values of " + ", ".join("item%d" % k for k in ASK)
    q += ". Write one line per item in the form itemN=value and nothing else."
    return ("Document %d. " % i + body + q, [values[k] for k in ASK], LONG_LIMIT)


def extract(text):
    found = {int(k): int(v) for k, v in re.findall(r"item(\d+)\s*=\s*(\d+)", text)}
    return [found.get(k) for k in ASK]


def score(content, reasoning, gold):
    if isinstance(gold, str):
        matches = re.findall(r"#### (\-?[0-9.,]+)", content)
        answer = [normalize(matches[-1]) if matches else None]
        reference, legacy = [gold], answer
    else:
        answer, reference = extract(content), gold
        legacy = extract((reasoning + " || " + content)[-1200:])
    def counts(values):
        return "".join("M" if v is None else "R" if v == target else "W"
                       for v, target in zip(values, reference))
    return dict(answer=digest(json.dumps(answer)), full=digest(content),
                exact=digest(json.dumps([reasoning, content])), score=counts(answer),
                legacy=counts(legacy))


def stream(stream_body, mark=TIMING):
    first = last = None
    content, reasoning, usage = [], [], {}
    done = False
    finish = None
    for line in stream_body:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            break
        packet = json.loads(payload)
        if packet.get("error"):
            raise ValueError("stream error")
        if packet.get("usage"):
            usage = packet["usage"]
        for c in packet.get("choices", []):
            d = c.get("delta") or {}
            think = d.get("reasoning_content") or d.get("reasoning")
            words = d.get("content")
            if think or words:
                last = mark()
                if first is None:
                    first = last
                if words:
                    content.append(words)
                if think:
                    reasoning.append(think)
            finish = c.get("finish_reason") or finish
    if not done or first is None or finish not in ("length", "stop"):
        raise ValueError("incomplete stream")
    return first, last, "".join(content), "".join(reasoning), usage, finish


def request(url, model, phase, zero, number, sample):
    prompt, gold, limit = sample
    entry = dict(phase=phase, i=number, prompt=digest(prompt))
    payload = dict(model=model, messages=[dict(role="user", content=prompt)], max_tokens=limit,
                   temperature=0, stream=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    t = TIMING()
    try:
        with urllib.request.urlopen(req, timeout=1800) as reply:
            ft, last, content, reasoning, usage, finish = stream(reply)
        end = TIMING()
        isl, osl = usage.get("prompt_tokens"), usage.get("completion_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        entry.update(isl=isl, osl=osl, cached=cached, finish=finish, ttft=ft-t, span=last-ft,
                     **score(content, reasoning, gold))
    except Exception as exc:
        end = TIMING()
        entry.update(error=type(exc).__name__, status=getattr(exc, "code", None))
    entry.update(start=t-zero, end=end-zero)
    emit(kind="row", **entry)
    return entry


def run(url, model, phase, samples, concurrency):
    # Materialize the dataset outside the timed interval.
    emit(kind="begin", phase=phase, n=len(samples), conc=concurrency, epoch=time.time())
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        zero = TIMING()
        futures = [pool.submit(request, url, model, phase, zero, i, sample)
                   for i, sample in enumerate(samples)]
        records = [f.result() for f in futures]
    seconds = max(r["end"] for r in records) - min(r["start"] for r in records)
    errors = sum("error" in r for r in records)
    emit(kind="end", phase=phase, epoch=time.time(), seconds=seconds,
         n=len(records), errors=errors, usage=sum(bool(r.get("isl") and r.get("osl")) for r in records))
    if errors:
        raise RuntimeError("incomplete benchmark")
    return records


def main():
    url = os.environ["VLLM_URL"].rstrip("/") + "/v1/chat/completions"
    model = os.environ["SERVED_MODEL_NAME"]
    concurrency = int(os.environ.get("KVVAL_CONC", "24"))
    dataset = gsm8k(rows("train"), rows("test"))
    if len(dataset) != 1319:
        raise ValueError("gsm8k count")
    emit(kind="config", rev=REV, version=2, long_limit=LONG_LIMIT)
    warm = [("Compute %d + 7. Reply in the form #### [number]." % i, str(i+7), 160) for i in range(16)]
    warm_rows = run(url, model, "warmup", warm, 8)
    if any(not r.get("isl") or not r.get("osl") for r in warm_rows):
        raise RuntimeError("stream usage missing")
    for r in range(6):
        run(url, model, "long%d" % (r+1), [long_input(i,r) for i in range(24)], concurrency)
    run(url, model, "gsm8k", dataset, 40)
    emit(kind="complete", epoch=time.time())
    time.sleep(75)


if __name__ == "__main__":
    main()
