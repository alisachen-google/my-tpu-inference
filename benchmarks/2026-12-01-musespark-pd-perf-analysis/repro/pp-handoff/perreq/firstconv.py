"""firstconv.py <export.jsonl> <lanes>: the first <lanes> conversations of a run (the ones each lane starts on)
against all later ones: requests each, turn range, tokens per request, and when the last of them ends."""
import collections, json, statistics as st, sys
rows = []
for line in open(sys.argv[1]):
    r = json.loads(line); m, d = r["metadata"], r["metrics"]
    if m.get("was_cancelled") or "input_sequence_length" not in d: continue
    rows.append((m["request_start_ns"], m["request_end_ns"], m["conversation_id"], m.get("turn_index"), m.get("benchmark_phase"),
                 d["input_sequence_length"]["value"], d.get("output_sequence_length", {}).get("value", 0)))
rows.sort(); L = int(sys.argv[2]); t0 = rows[0][0]
conv = collections.OrderedDict()
for s, e, c, ti, ph, i, o in rows:
    conv.setdefault(c, []).append((s, e, ti, ph, i, o))
ids = list(conv); first, later = ids[:L], ids[L:]
def desc(name, cs):
    n = [len(conv[c]) for c in cs]; tok = [i + o for c in cs for (_, _, _, ph, i, o) in conv[c]]
    t_first = [conv[c][0][2] for c in cs]; t_last = [conv[c][-1][2] for c in cs]
    end = [(conv[c][-1][1] - t0) / 1e9 / 60 for c in cs]
    print(f"{name}: {len(cs)} conversations, {sum(n)} requests; requests each p10/p50/p90 {sorted(n)[len(n)//10]}/{int(st.median(n))}/{sorted(n)[len(n)*9//10]}; "
          f"first turn index p50 {int(st.median(t_first))}, last p50 {int(st.median(t_last))}; tokens per request {sum(tok)/len(tok)/1e3:.1f}K; "
          f"last request ends at minute p50 {st.median(end):.0f}, max {max(end):.0f}")
desc("first conversations (one per lane)", first); desc("later conversations", later)
dur = (rows[-1][1] - t0) / 1e9 / 60
print(f"run length {dur:.0f} min, {len(rows)} requests")
print("| Minute of run | Requests | From first conversations | Tokens per request | First conversations still open |")
print("|---|---|---|---|---|")
fs = set(first)
for b in range(0, int(dur) + 1, 10):
    sel = [(c, i + o) for s, e, c, ti, ph, i, o in rows if b <= (s - t0) / 1e9 / 60 < b + 10]
    if not sel: continue
    nf = sum(1 for c, _ in sel if c in fs)
    still = sum(1 for c in first if (conv[c][-1][1] - t0) / 1e9 / 60 >= b + 10)
    print(f"| {b} to {b + 10} | {len(sel)} | {nf / len(sel) * 100:.0f}% | {sum(t for _, t in sel) / len(sel) / 1e3:.0f}K | {still} |")
