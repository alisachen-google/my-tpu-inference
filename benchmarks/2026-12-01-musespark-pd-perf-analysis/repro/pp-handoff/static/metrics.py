"""Pair static request IDs, validate coverage, and compute separate client metrics by phase."""
import collections
import gzip
import json
import statistics as stats
import random
import sys
from pathlib import Path

counts = {"warmup":16, **{f"long{i}":24 for i in range(1,7)}, "gsm8k":1319}
groups = {"cold":["long1"], "repeat":[f"long{i}" for i in range(2,7)], "gsm8k":["gsm8k"]}


def parse(lines):
    phases = collections.defaultdict(lambda: {"rows":{}})
    decoder = json.JSONDecoder()
    for raw in lines:
        if b'PDBENCH {' not in raw:
            continue
        try:
            line = raw.split(b'PDBENCH ',1)[1].decode()
            event, _ = decoder.raw_decode(line)
        except (UnicodeError, ValueError):
            continue
        kind = event["kind"]
        if kind not in ("row", "begin", "end"):
            continue
        dst = phases[event["phase"]]
        key = kind
        if kind=="row":
            dst, key = dst["rows"], event["i"]
        if dst.setdefault(key,event)!=event:
            raise ValueError("Different records for one request")
    return dict(phases)


def validate(data, scope=counts):
    for k in scope:
        value=data[k]
        rows=value["rows"]
        if sorted(rows)!=list(range(counts[k])):
            raise ValueError("missing ids "+k)
        if value['begin']['n']!=len(rows) or value['end']['n']!=len(rows):
            raise ValueError("count mismatch "+k)
        if value["end"]["errors"] or any("error" in r for r in rows.values()):
            raise ValueError("request error "+k)
        if any(not r.get("isl") or not r.get("osl") for r in rows.values()):
            raise ValueError("missing tokens "+k)
        secs=max(r["end"] for r in rows.values())-min(r["start"] for r in rows.values())
        if abs(secs-value["end"]["seconds"])>.001:
            raise ValueError("wall time mismatch "+k)


def metrics(data, scope, *, chips=8):
    assert chips in (8,12,16)
    validate(data,scope)
    rows=[r for k in scope for r in data[k]['rows'].values()]
    seconds=sum(data[k]["end"]["seconds"] for k in scope)
    ttft=[r["ttft"] for r in rows]
    rates=[(r["osl"]-1)/r["span"] for r in rows if r["span"]>0 and r["osl"]>1]
    score=collections.Counter("".join(r["score"] for r in rows))
    legacy=collections.Counter("".join(r["legacy"] for r in rows))
    isl=sum(r["isl"] for r in rows)
    osl=sum(r["osl"] for r in rows)
    return dict(n=len(rows),seconds=round(seconds,4),errors=0,
                rps=round(len(rows)/seconds,4),tpc=round((isl+osl)/chips/seconds,2),
                opc=round(osl/chips/seconds,2),isl=isl,osl=osl,
                hit_pct=round(100*sum(r["cached"] for r in rows)/isl,3) if all(r["cached"] is not None for r in rows) else None,
                mean_ttft=round(stats.fmean(ttft),4),p90_ttft=round(stats.quantiles(ttft,n=10,method="inclusive")[8],4),
                valid=len(rates),p90=round(stats.quantiles(rates,n=10,method="inclusive")[0],2) if len(rates)>1 else None,
                cut=sum(r["finish"]=="length" for r in rows),right=score["R"],wrong=score["W"],missing=score["M"],
                total=sum(score.values()),all_right=sum(set(r["score"])=={"R"} for r in rows),
                legacy_right=legacy["R"],legacy_wrong=legacy["W"],legacy_missing=legacy["M"])


def compare(a,b,scope, *,chips=8):
    am, bm = metrics(a,scope,chips=chips),metrics(b,scope,chips=chips)
    paired=collections.Counter()
    delta=collections.Counter()
    for k in scope:
        if a[k]["begin"]["conc"]!=b[k]["begin"]["conc"]:
            raise ValueError("concurrency differs")
        for i,left in a[k]["rows"].items():
            right=b[k]["rows"][i]
            if left["prompt"]!=right["prompt"] or left["isl"]!=right["isl"]:
                raise ValueError("request mismatch")
            if len(left["score"])!=len(right["score"]):
                raise ValueError("different expected answer count")
            if "M" not in left["score"] and "M" not in right["score"]:
                paired["answered_both"]+=1
                paired["answered_equal"]+=int(left["answer"]==right["answer"])
            for field in ("answer","full","exact"):
                paired[field+"_equal"]+=int(left[field]==right[field])
            for l,r in zip(left["score"],right["score"],strict=True):
                paired[l+r]+=1
            delta[i]+=right['score'].count("R")-left['score'].count("R")
    # Resample whole documents, keeping all rounds and all answers together.
    draws=random.Random(3172)
    vals=list(delta.values())
    changes=sorted(100*sum(draws.choices(vals,k=len(vals)))/am['total'] for _ in range(3000))
    gains={k:round(100*(bm[k]/am[k]-1),3) if am[k] and bm[k] else None
           for k in ['rps','tpc','opc','p90','mean_ttft','p90_ttft']}
    def elapsed(d):
        return sum(d[k]["end"]["seconds"] for k in scope)
    for k,field in [("tpc",lambda z:z["isl"]+z["osl"]),("opc",lambda z:z["osl"])]:
        if field(am):
            gains[k]=round(100*(field(bm)*elapsed(a)/(field(am)*elapsed(b))-1),3)
    return dict(before=am,after=bm,percent_change=gains,matched=dict(paired),
                accuracy_change_pp=round(100*sum(vals)/am["total"],3),
                paired_bootstrap_95_pp=[round(changes[i],3) for i in (75,2924)])


def load(n):
    with gzip.open(Path("stall",n+".static.gz"),"rb") as src:
        return parse(src)


if __name__=="__main__":
    a,b=map(load,sys.argv[1:3])
    print(json.dumps({k:compare(a,b,v) for k,v in groups.items()},indent=2))
