"""envdiff.py <yaml A> <yaml B>: every server and client setting that differs between two P/D jobs, nested JSON opened. A yaml is a dry render or the output of `cdkx job recipe <id>`.
Check a launch line with it before launching: a setting that a wave script adds and a bare matched.sh call lacks does not show anywhere else."""
import sys,yaml,json
def get(p):
    out={}
    def walk(x,c=''):
        if isinstance(x,dict):
            if isinstance(x.get('name'),str) and 'env' in x: c=x['name']
            for e in x.get('env') or []:
                if e.get('name') in ('PREFILL_ENV','DECODE_ENV'):
                    def flat(v,pre):
                        for k,w in v.items():
                            if isinstance(w,str) and w[:1]=='{':
                                try: flat(json.loads(w),pre+k+'.'); continue
                                except ValueError: pass
                            out[pre+k]=str(w)
                    flat(json.loads(e['value']),e['name'][:-4]+': ')
                elif 'value' in e and not e['name'].startswith('CDK_'): out[f"{c}: {e['name']}"]=str(e['value'])
            for v in x.values(): walk(v,c)
        elif isinstance(x,list):
            for v in x: walk(v,c)
    for d in yaml.safe_load_all(open(p)): walk(d or {})
    return out
a,b=get(sys.argv[1]),get(sys.argv[2])
for k in sorted(set(a)|set(b)):
    if a.get(k)!=b.get(k): print(f"{k}\n    A {str(a.get(k))[:200]}\n    B {str(b.get(k))[:200]}")
print(len(a),len(b),'settings')
