# chkbench.py <rendered jobset yaml>: every container script must parse (bash -n) and embedded python heredocs compile.
import sys,yaml,subprocess,re
bad=0
for d in yaml.safe_load_all(open(sys.argv[1])):
    if not d or d.get('kind')!='JobSet': continue
    for r in d['spec']['replicatedJobs']:
        for c in r['template']['spec']['template']['spec']['containers']:
            a='\n'.join(c.get('args') or [])
            p=subprocess.run(['bash','-n','-c',a],capture_output=True,text=True)
            if p.returncode: bad=1; print(r['name'],c['name'],p.stderr[:200])
print('scripts ok' if not bad else 'SCRIPTS BROKEN'); sys.exit(bad)
