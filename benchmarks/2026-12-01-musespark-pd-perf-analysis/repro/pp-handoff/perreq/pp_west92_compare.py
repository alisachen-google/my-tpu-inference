"""Reconcile West8 device, batch and client evidence without exporting any request IDs.

Run pp_busy_ranks.py --indexed-1p2d first, then invoke this script from the
private run root. D underfill is a sampled conditional rate. P counters exclude
partial wall seconds. Client streams are integrated over the full scored interval.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import statistics as st

from pp_busy_ranks import archive
from pp_pilot_windows import stats


def clients(name):
    records = {}
    with archive(Path("perreq", name+".jsonl"), ".__cold135.zst") as f:
        for line in f:
            row = json.loads(line)
            m, a = row["metadata"], row["metrics"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            k = tuple(m[x] for x in ("conversation_id", "turn_index", "source_trace_id",
                                    "source_outer_idx", "agent_depth"))
            assert k not in records and not row.get("error")
            i, o, t, h = (a[x]["value"] for x in ("input_sequence_length",
                           "output_sequence_length", "time_to_first_token",
                           "usage_prompt_cache_read_tokens"))
            itl = a.get("inter_token_latency", {}).get("value", 0)
            records[k] = (m["request_start_ns"], m["request_end_ns"], i, o, t, itl, i-h)
    return records


def time_s(s):
    return int(datetime.fromisoformat(s[1:20].decode()).replace(tzinfo=timezone.utc).timestamp())


def batch_log(name, left, right):
    tag = b" PP0 " if "-pp" in name else b" TP0 "
    a = []
    with archive(Path("stall", name+".prefill.gz"), ".__stall49.zst") as f:
        for s in f:
            if tag not in s[:52] or b"] Prefill batch," not in s:
                continue
            t = time_s(s)
            if not left < t < right:
                continue
            v = dict(re.findall(rb"#([\w-]+): (\d+)", s))
            num, new, hbm, host, hit, wait = (int(v[k]) for k in (
                b"new-seq", b"new-token", b"hbm-hit-token", b"host-hit-token",
                b"cached-token", b"queue-req"))
            assert hbm+host == hit
            a.append((t, num, new, hbm, host, wait))
    return a


def decode_log(name, left, right):
    per_sec = defaultdict(list)
    for plane in ("decode", "decode2"):
        with archive(Path("stall", name+"."+plane+".gz"), ".__stall49.zst") as f:
            for s in f:
                if b"] Decode batch," not in s or b" TP0 " not in s[:52]:
                    continue
                t = time_s(s)
                if not left < t < right:
                    continue
                v = dict(re.findall(rb"#([\w-]+): (\d+)", s))
                per_sec[plane, t].append(tuple(int(v[k]) for k in (
                    b"running-req", b"queue-req", b"transfer-req", b"prealloc-req")))
    return per_sec


def rate(z, lo, hi, chips=12):
    rr = [r for r in z if lo <= r[1] <= hi]
    values = stats(rr, (hi-lo)/1e9, chips)
    stream_ns = sum(max(0, min(end, hi) - max(start+ttft*1e6, lo))
                    for start, end, i, o, ttft, *_ in z)
    gen = sum(t[3] for t in rr)
    values.update(streams_per_D=stream_ns/(hi-lo)/2, output_per_stream_s=gen*1e9/stream_ns,
                  total_per_output=sum(t[2]+t[3] for t in rr)/gen,
                  new_per_output=sum(t[6] for t in rr)/gen,
                  mean_isl=st.mean(t[2] for t in rr), mean_osl=st.mean(t[3] for t in rr))
    return values


def analyze(n, cap, p):
    z = clients(n)
    lo, hi = min(t[0] for t in z.values()), max(t[1] for t in z.values())
    values = rate(z.values(), lo, hi)
    digest = json.loads(Path("stall", n+".digest.json").read_bytes())
    assert values["n"] == digest["good"] == digest["profiled"] and not digest["output_error"]
    for field, key, eps in (("total","tpc",.02), ("output","otps",.06), ("p90","p90",.02)):
        assert abs(values[field] - digest[key]) < eps, (n, field, values[field], digest[key])
    left, right = lo//10**9, hi//10**9
    wall = right-left-1
    P = batch_log(n, left, right)
    D = decode_log(n, left, right)
    assert P and D
    output = sum(r[3] for r in z.values())
    sec = (hi-lo)/1e9
    q = defaultdict(list)
    for t, *_, w in P:
        q[t].append(w)
    known = {t:st.mean(a) for t,a in q.items()}
    def mean_d(fn):
        return st.mean(st.mean(fn(*row) for row in samples) for samples in D.values())
    new, hbm, host = (sum(t[k] for t in P) for k in (2, 3, 4))
    full = new+hbm+host
    m = dict(name=n, cap=cap, seconds=sec, **values,
             P_calls=len(P), new=new, new_per_s=new/wall,
             new_per_call=new/len(P), calls_per_s=len(P)/wall,
             pack_pct=100*new/(8192*len(P)), large_pct=100*sum(t[2]>=4096 for t in P)/len(P),
             full_pct=100*sum(t[2]==8192 for t in P)/len(P),
             multi_pct=100*sum(t[1]>1 for t in P)/len(P), seq_per_call=st.mean(t[1]for t in P),
             hbm_pct=100*hbm/full, host_pct=100*host/full, new_pct=100*new/full,
             host_per_s=host/wall, host_per_output=host/output,
             P_sec_sampled=len(known), P_queue5_sec=sum(v>=5 for v in known.values()),
             D_replica_s_sampled=len(D), D_sampled_rows=mean_d(lambda r,*_:r),
             D_full_pct=100*mean_d(lambda r,*_:int(r==cap)),
             D_under_no_ready_pct=100*mean_d(lambda r,w,*_:int(r<cap and w==0)),
             D_under_wait_transfer_pct=100*mean_d(lambda r,w,t,p:int(r<cap and w==0 and t>0)),
             D_transfer=mean_d(lambda r,w,t,p:t), D_prealloc=mean_d(lambda r,w,t,p:p))
    with (p/(n+".ranks.csv")).open() as f:
        raw = list(csv.DictReader(f))
    assert len(raw)==24 and all(abs(sec-float(r["seconds"]))<.001 for r in raw)
    for side in ("P","D"):
        ranks = [r for r in raw if r["role"].startswith(side)]
        assert len(ranks) == (8 if side=="P" else 16)
        for k in ("busy","forward","target","draft","other","empty","mul"):
            elapsed = st.mean(float(r[k]) for r in ranks)
            m[side+"_"+k+"_pct"] = 100*elapsed/sec
            m[side+"_"+k+"_chip_us_per_output"] = 1e6*elapsed*len(ranks)/2/output
        m[side+"_replica_busy"] = " / ".join(
            f"{100*st.mean(float(r['busy'])for r in ranks if r['role']==role)/sec:.3f}"
            for role in sorted(set(v["role"] for v in ranks)))
    return m,z


def compare(baseline, candidate):
    lo = max(min(v[0] for v in z.values()) for z in (baseline,candidate))
    hi = min(max(v[1] for v in z.values()) for z in (baseline,candidate))
    keys = set(baseline) & set(candidate)
    common = [k for k in sorted(keys,key=str)
              if baseline[k][5]>0 and candidate[k][5]>0]
    for name,z in (("PP",baseline), ("SP+EP",candidate)):
        for window,begin,end in [("overlap",lo,hi), ("middle",lo+300*10**9,hi-300*10**9)]:
            yield dict(engine=name,window=window,seconds=(end-begin)/1e9,
                       **rate(z.values(),begin,end))
        for sub,fn in (("same_turn",lambda v:True),
                       ("long_256K",lambda v:v>=262144),
                       ("short_64K",lambda v:v<65536)):
            sel = [z[k]for k in common if fn(baseline[k][2])]
            m = stats(sel,1,12)
            del m["output"],m["total"]
            yield dict(engine=name,window=sub,n=m["n"],ttft_ms=m["ttft_ms"],p90=m["p90"],
                       mean_isl=st.mean(s[2] for s in sel),mean_osl=st.mean(s[3] for s in sel),
                       new_per_output=sum(s[6]for s in sel)/sum(s[3]for s in sel))


def write(dst, rows):
    with dst.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,6)if isinstance(v,float)else v for k,v in row.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_dir",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    all_rows=[]
    pair=[]
    for tag,cap in (("pp66",4),("spep66",4),("pp60",3),("spep60",3),
                    ("pp72",4),("pp80",8),("spep80",8)):
        row,z=analyze("f29-"+tag+"-8",cap,args.rank_dir)
        print(row["name"],row["total"],row["p90"],row["P_calls"],flush=True)
        all_rows.append(row)
        if tag.endswith("66"):
            pair.append(z)
            if len(pair)==2:
                write(args.out/"PP8_WEST92_MATCH_JAN02.csv",list(compare(*pair)))
    write(args.out/"PP8_WEST92_JAN02.csv",all_rows)
