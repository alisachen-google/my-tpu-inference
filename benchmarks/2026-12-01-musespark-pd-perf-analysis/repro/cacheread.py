"""cacheread.py <name> ...: measured cache read of the timed phase from perreq/<name>.jsonl."""
import json, sys, os
P = os.path.dirname(os.path.abspath(__file__))
for n in sys.argv[1:]:
    inp = c = out = k = fail = 0; s = e = None
    for line in open(os.path.join(P, n + ".jsonl")):
        try: r = json.loads(line)
        except ValueError: continue
        md, mx = r["metadata"], r.get("metrics", {})
        if md.get("benchmark_phase") != "profiling": continue
        v = lambda key: (mx.get(key) or {}).get("value")
        s = md["request_start_ns"] if s is None else min(s, md["request_start_ns"]); e = md["request_end_ns"] if e is None else max(e, md["request_end_ns"])
        i = v("usage_prompt_tokens")
        if i is None: fail += 1; continue
        inp += i; c += v("usage_prompt_cache_read_tokens") or 0; out += v("output_sequence_length") or v("usage_completion_tokens") or 0; k += 1
    print(f"{n}: requests {k}, failed {fail}, cache read {100*c/inp:.2f}%, uncached per request {(inp-c)/k:,.0f}, uncached total {(inp-c)/1e6:.1f}M, output tok/s {out/((e-s)/1e9):.0f}")
