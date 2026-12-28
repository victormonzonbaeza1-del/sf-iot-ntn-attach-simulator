"""Load experiment in steady operation: requests arrive for several days and the first ones are not scored. This is the load experiment of the paper.
Usage: python sf_steady.py (after sf_experiments.py; writes steady_sweep.csv, steady_rules.csv, steady_days.csv)"""
import csv, json, multiprocessing as mp, os, time
import numpy as np
import sfattach as A, sf_experiments as E, sfjoint as J, sfrules as Q
P=E.P; H=E.H; pls={}; plan0=J.plan_on_satellite
RULES={"rule-same":("same",1),"rule-next":("next",2),"rule-revisit":("revisit",2),"rule-spray":("spray",2)}
def by_rule(name):
    rule,K=RULES[name]
    def f(fc,N,i,e1,s1,tq,jq,view,P,rng,H):
        c=[x[x[:,1]>e1]-s1 for x in fc]; return 0.,Q.choose(rule,K,c,N,i,tq,jq,H)
    return f
def job(a):
    n,rho,pol,seed=a; p=P; J.plan_on_satellite=plan0; q=pol
    if pol in RULES: J.plan_on_satellite=by_rule(pol); q="joint-blind"          # same ground rule for all, restricted to the list of the rule
    if pol=="joint-aware-2": p={**P,"max_satellites":2}; q="joint-aware"
    d,rej,cop,ls,lost,day=J.simulate(pls[n],p,rho,q,seed); return a,d,rej,cop,ls,lost,day
def main():
    t0=time.time(); ctx=mp.get_context("fork")
    with ctx.Pool(4) as p: pls.update(p.map(E.build,["K25","K5"]))
    seeds=[500+s for s in range(P["seeds"])]
    A1=[(c,r,q) for c in ("K25","K5") for r in P["loads"] if c=="K25" or r>=.05 for q in ("flood","ground","joint-blind","joint-aware")]
    A2=[("K25",r,q) for r in (.1,.4,.8) for q in (*RULES,"joint-aware-2")]
    jobs=sorted([k+(s,) for k in A1+A2 for s in seeds],key=lambda x:-x[1]*(5 if x[0]=="K25" else 1)); out={}
    with ctx.Pool(4,maxtasksperchild=1) as p:
        for i,v in enumerate(p.imap_unordered(job,jobs,chunksize=1)):
            out[v[0]]=v[1:]
            if i%20==0: print(i,len(jobs),"%.0f"%(time.time()-t0),flush=True)
    days=[]
    def row(k):
        z=[out[k+(s,)] for s in seeds]; m=[x[5]>=P["warmup_days"] for x in z]; d,e,c,l,f=(np.concatenate([x[i][y] for x,y in zip(z,m)]) for i in range(5)); w=[100*(x[0][y]<=24).mean() for x,y in zip(z,m)]
        if k[1]>=.4:
            for t in range(P["arrival_days"]): days.append([*k,t,round(100*np.mean(np.concatenate([x[0][(x[5]>=t)&(x[5]<t+1)] for x in z])<=24),1)])
        return [*k,len(d)]+[round(x,3) for x in (d.mean(),np.quantile(d,.95),100*(d<=24).mean(),min(w),max(w),e.mean(),c.mean(),l.mean(),f.mean())]
    head="constellation,rho_single_copy,policy,attaches,mean_h,p95_h,within24h_pct,within24h_seed_min,within24h_seed_max,rejected_attempts,copies_per_ue,list_size,unanswered_attempts".split(",")
    r1=[row(k) for k in A1]; r2=[row(k) for k in A2]; E.save("steady_sweep.csv",head,r1); E.save("steady_rules.csv",head,r2); E.save("steady_days.csv",["constellation","rho","policy","day","within24h_pct"],days)
    for r in r1+r2: print(*r,sep="|")
    print("DAYS")
    for k in sorted({tuple(x[:3]) for x in days}): print(*k,[x[4] for x in days if tuple(x[:3])==k])
    print("done %.0f s"%(time.time()-t0))
if __name__=="__main__": main()
