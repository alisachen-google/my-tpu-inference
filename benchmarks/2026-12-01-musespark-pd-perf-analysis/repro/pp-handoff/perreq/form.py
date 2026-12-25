import gzip,re,sys,collections
# form.py <file> [t0 t1]: shares of wall for PPFORM stalls (by reason) and launch segments on stage 0
f=sys.argv[1]; t0=sys.argv[2] if len(sys.argv)>2 else '00:00:00'; t1=sys.argv[3] if len(sys.argv)>3 else '99'
st=collections.Counter(); pre=collections.Counter(); seg=collections.Counter(); hold=[]; first=last=None; n=0; dt=0; full=collections.Counter()
sec=lambda h:int(h[:2])*3600+int(h[3:5])*60+int(h[6:8])
for l in (gzip.open(f,"rt",errors="replace") if f.endswith(".gz") else open(f,errors="replace")):
    m=re.search(r' (\d\d:\d\d:\d\d) ',l)
    if not m or not t0<=m[1]<=t1 or 'PPFORM' not in l: continue
    first=first or m[1]; last=m[1]
    kv=dict(re.findall(r'(\w+)=(\S+)',l))
    if 'PPFORM stall' in l and kv.get('end')!='tick':
        st[kv['reason']]+=float(kv['ms'])
        if float(kv.get('pcap',0)): full[kv['reason'],'locked>=85%' if float(kv['plock'])/float(kv['pcap'])>=.85 else 'pool free']+=float(kv['ms'])
    elif 'PPFORM launch' in l:
        n+=1; dt+=float(kv['dt_ms'])
        for k,v in kv.items():
            if k in ('form','match','evict','hostload','fence','slot','result','release','vote','chunk','hievt','ingest','boot','xchg','launch','handoff','ctl','other'): seg[k]+=float(v)
    elif 'PPFORM release' in l: hold.append({k:float(kv[k]) for k in ('res_own_ms','res_all_ms','all_seen_ms','seen_rel_ms','hold_ms')})
w=1e3*(sec(last)-sec(first)); print(f'{first}-{last} launches {n}, sum dt {dt/w*100:.0f}% of wall')
print('stall % of wall:',', '.join(f'{k} {v/w*100:.1f}' for k,v in st.most_common(10)))
print('  by pool:',', '.join(f'{k[0]}/{k[1]} {v/w*100:.1f}' for k,v in full.most_common(8)))
print('launch segments % of wall:',', '.join(f'{k} {v/w*100:.1f}' for k,v in seg.most_common(12)))
if hold: print('release hold mean ms:',{k:round(sum(h[k] for h in hold)/len(hold)) for k in hold[0]},'n',len(hold))
