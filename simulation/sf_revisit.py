"""Variants of the lowest-revisit rule: mean or longest gap, greedy or exhaustive (two satellites). Same requests as sf_compare.py.
Usage: python sf_revisit.py (needs numpy and sgp4; about 20 s; writes revisit_variants.csv)"""
import collections, itertools
import numpy as np, sfattach as A, sf_experiments as E, sfrules as Q
H=E.H; PS,PF=E.PS,E.PF
def maxgap(t): return np.diff(np.r_[0.,np.sort(t),H]).max()
def greedy(f,K,N,tq,jq):
    S=[]
    for _ in range(K): S.append(int(np.argmin([np.inf if j in S else f(tq[np.isin(jq,S+[j])]) for j in range(N)])))
    return S
def main():
    d=collections.defaultdict(list)
    for n in ("K5","K25"):
        pl=E.build(n)[1]; g=np.random.default_rng(11)
        for q in range(300):
            r=A.Req(pl,q%len(E.UES),g.uniform(0,15*86400),H); r.sample(g,200,PS,PF); Re,be=r.sample(g,100,PS,PF); c={}
            for K in (1,2,3):
                c["mean gap greedy",K]=Q.choose("revisit",K,r.fc,r.N,r.i,r.tq,r.jq,H); c["max gap greedy",K]=greedy(maxgap,K,r.N,r.tq,r.jq)
            by=[r.tq[r.jq==j] for j in range(r.N)]; prs=list(itertools.combinations(range(r.N),2))
            for nm,f in (("mean gap",lambda t:Q.wait(t,H)),("max gap",maxgap)): c[nm+" exhaustive",2]=list(min(prs,key=lambda p:f(np.r_[by[p[0]],by[p[1]]])))
            for (nm,K),S in c.items(): d[n,nm,K].append(A.run_timer(r,Re,be,S,0,True,False)[0].mean()/3600)
    with open("revisit_variants.csv","w") as f:
        f.write("case,criterion,copies,mean_delay_h\n")
        for k,v in d.items(): f.write(f"{k[0]},{k[1]},{k[2]},{np.mean(v):.3f}\n")
if __name__=="__main__": main()
