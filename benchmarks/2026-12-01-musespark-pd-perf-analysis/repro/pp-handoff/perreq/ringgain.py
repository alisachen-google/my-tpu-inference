"""ringgain.py: what a faster prefill launch rate is worth at 80 to 128 lanes. *Estimate*, closed loop with one queue.
requests/s X = lanes / (R0 + W), W = k * rho / (1 - rho) / g, rho = X / (g * capacity)
capacity = new tokens/s while 3+ requests queue (satur.py) / computed tokens per request (causes.py); W = queue time per request and X, seconds 300-900, from the
run's exports; R0 = lanes/X - W (client gap, prefill, transfer, decode); g = launch rate against today (relayloop with DEPTHS). Not in it: decodes that slow down with more lanes, and a hit
rate that falls with them. Both make the real numbers lower at 112 and 128 lanes, for every g."""
RUNS={ # capacity tokens/s, computed tokens, requests, X 300-900, queue s
 'v-ctl27':(19.9e3,14.82e6,2681,3.225,4.59),'v-c27':(21.0e3,14.54e6,2817,3.435,3.04),'v-mv27':(23.7e3,14.80e6,2973,3.710,1.25),'v-mvc27':(23.9e3,15.39e6,2959,3.685,1.14)}
def fit(r):
    cap,comp,n,X,W=RUNS[r]; C=cap/(comp/n); rho=X/C; return C,W*(1-rho)/rho,80/X-W,rho
def solve(lanes,C,k,R0,g):
    lo,hi=0.0,g*C*.99999
    for _ in range(80):
        x=(lo+hi)/2; rho=x/(g*C); W=k/g*rho/(1-rho)
        if x*(R0+W)<lanes: lo=x
        else: hi=x
    return x,W,rho
if __name__=='__main__':
    for r in RUNS: C,k,R0,rho=fit(r); print(f'{r}: capacity {C:.2f} requests/s, load {rho:.0%}, k {k:.2f} s, rest of the cycle {R0:.1f} s')
    for r in ('v-mv27','v-mvc27'):
        C,k,R0,_=fit(r); print(f'\nfrom {r}\n| lanes | today: requests/s, load, queue s | depth 3 fixed (+13.7% launches) | depth 5 fixed (+23.6%) | depth 8 fixed (+32.8%) |\n|---|---|---|---|---|')
        for lanes in (80,96,112,128):
            a=solve(lanes,C,k,R0,1.0); print(f'| {lanes} | {a[0]:.2f}, {a[2]:.0%}, {a[1]:.1f} |',' | '.join('%.2f (%+.1f%%), %.1f s'%(b[0],100*(b[0]/a[0]-1),b[1]) for b in (solve(lanes,C,k,R0,g) for g in (1.137,1.236,1.328))),'|')
