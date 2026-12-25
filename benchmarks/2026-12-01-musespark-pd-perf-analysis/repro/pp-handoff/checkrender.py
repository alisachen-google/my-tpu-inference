#!/usr/bin/env python3
"""checkrender.py <rendered.yaml>...: bash -n on every container script of a dry render; prints chips and failures. Exit 1 on any failure."""
import subprocess, sys, yaml
fail = 0
for f in sys.argv[1:]:
    n = bad = chips = 0
    for d in yaml.safe_load_all(open(f)):
        for rj in ((d or {}).get('spec') or {}).get('replicatedJobs', []):
            js = rj['template']['spec']; ps = js['template']['spec']
            for c in ps.get('initContainers', []) + ps['containers']:
                chips += int(((c.get('resources') or {}).get('requests') or {}).get('google.com/tpu', 0)) * js.get('parallelism', 1) * rj.get('replicas', 1)
                for x in (c.get('command') or []) + (c.get('args') or []):
                    if '\n' in x:
                        r = subprocess.run(['bash', '-n'], input=x, universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE); n += 1
                        if r.returncode: bad += 1; print(rj['name'], c['name'], r.stderr[:300])
    fail += bad or not n
    print(f.split('/')[-1], 'chips', chips, 'scripts', n, 'bad', bad)
sys.exit(1 if fail else 0)
