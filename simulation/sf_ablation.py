"""Ablation of the timer and the list, and effect of a wrong UE position, with the settings of the paper (params.json, 300 requests, 200 planning and 100 scoring scenarios).
1. Timer and list apart: both, list only, timer only, neither. 2. The satellite plans with a wrong UE position.
Usage: python sf_ablation.py    (run next to sf_experiments.py; writes ablation_*.csv and position_*.csv)"""
import csv, multiprocessing as mp, os, time
import numpy as np
import sfattach as A, sf_experiments as E, sfjoint as J
H=E.H; PS,PF,MU,P=E.PS,E.PF,E.MU,E.P; NQ=300; pls={}
en=P["energy"]; TRY=en["listen_s"]*en["ue_rx_w"]+en["try_tx_s"]*en["ue_tx_w"]+en["try_dl_s"]*en["ue_rx_w"]
FIN=en["listen_s"]*en["ue_rx_w"]+en["attach_tx_s"]*en["ue_tx_w"]+en["attach_dl_s"]*en["ue_rx_w"]
def score(x,e,l): return [x.mean()/3600,e.mean(),100*(x<=86400).mean(),(1+e.mean()+l.mean())*TRY+FIN+en["ue_psm_w"]*x.mean()]
def ablation(n):
    pl=pls[n]; g=np.random.default_rng(11); rows=[]                         # seed and draw order of sf_experiments.policies
    for q in range(NQ):
        r=A.Req(pl,q%len(E.UES),g.uniform(0,15*86400),H); R,b=r.sample(g,200,PS,PF); X=r.X(R,b); Re,be=r.sample(g,100,PS,PF)
        for K in (1,2,3,4,r.N):
            S=A.greedy(X,K); T=A.best_timer(r,R,b,S,True,MU); Tn=A.best_timer(r,R,b,S,False,MU)
            for nm,th,li in (("timer+list",T,True),("list only",0,True),("timer only",Tn,False),("neither",0,False)):
                rows.append([n,K,nm,q]+score(*A.run_timer(r,Re,be,S,th,li,False)))
    return rows
def shift(p,d,az):
    la,lo=np.radians(p); x=d/6371.; l2=np.arcsin(np.sin(la)*np.cos(x)+np.cos(la)*np.sin(x)*np.cos(az))
    return float(np.degrees(l2)),float(np.degrees(lo+np.arctan2(np.sin(az)*np.sin(x)*np.cos(la),np.cos(x)-np.sin(la)*np.sin(l2))))
def run(r,te,R,b,S,T,late):
    """List S, timer T. late: a pass already in progress at T still counts if at least 60 s of it are left (the shortest pass the model accepts)."""
    inS=np.isin(r.jq,S); has=r.tq[None]>=R[:,r.jq]; can=(te>=T+60) if late else (r.tq>=T)
    att=b&(inS&can)[None]; ok=att&has; h=ok.any(1); k=np.where(h,ok.argmax(1),len(r.tq)); before=np.arange(len(r.tq))[None]<k[:,None]
    return np.where(h,np.maximum(r.tq,T if late else 0)[np.minimum(k,len(r.tq)-1)],r.H),(att&~has&before).sum(1),((inS&can)[None]&~b&before).sum(1)
def position(d):
    U=E.UES; az=np.random.default_rng(3).uniform(0,2*np.pi,NQ); nu=len(U)          # one random direction per request, same for every distance
    pl=A.Plan(A.kineis(25),E.ST["all"],list(U)+[shift(U[q%nu],d,az[q]) for q in range(NQ)],P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"])
    g=np.random.default_rng(11); rows=[]
    for q in range(NQ):
        t0=g.uniform(0,15*86400); r=A.Req(pl,q%nu,t0,H); w=A.Req(pl,q%nu,t0,H); sp=pl.sp[q%nu]; k=np.searchsorted(sp[:,0],t0); f=sp[k+1:]; f=f[f[:,0]<=r.s1+H]; te=f[:,1]-r.s1
        s=pl.sp[nu+q]; s=s[(s[:,0]>r.s1)&(s[:,0]<=r.s1+H)] if d else f; s=s[~((s[:,2]==r.i)&(s[:,0]<r.s1+900))]     # passes predicted at the wrong position, without the pass of the request
        w.tq=s[:,0]-r.s1; w.jq=s[:,2].astype(int); R,b=w.sample(g,200,PS,PF); X=w.X(R,b); g2=np.random.default_rng((77,q)); Re,be=r.sample(g2,100,PS,PF)
        g=np.random.default_rng((11,q))
        for K in (1,2):
            S=A.greedy(X,K); T=A.best_timer(w,R,b,S,True,MU)
            for nm,th,late in (("timer, pass start needed",T,False),("timer, pass in progress counts",T,True),("timer 5 min early, pass start needed",max(0,T-300),False),("timer 5 min early, pass in progress counts",max(0,T-300),True),("list only",0,False)):
                rows.append([d,K,nm,q]+score(*run(r,te,Re,be,S,th,late)))
    return rows
keep=J.fast_timer
def load(a):
    n,rho,timer,sd=a; J.fast_timer=keep if timer else (lambda *x:(0.,0.)); x=J.simulate(pls[n],P,rho,"joint-aware",sd); return a,x[0],x[1],x[4]
def go(j): return j[0],globals()[j[0]](j[1])
def ci(v,units,B=4000):
    """95 % bootstrap interval of the mean, resampling UE positions (each has two requests)."""
    m=np.array([v[units==u].mean() for u in np.unique(units)]); g=np.random.default_rng(1); return np.quantile(m[g.integers(len(m),size=(B,len(m)))].mean(1),[.025,.975])
def summary(name,rows,base,col):
    D={}
    for r in rows: D.setdefault(tuple(r[:3]),[]).append(r[3:])
    out=[]
    for k,v in D.items():
        v=np.array(sorted(v),float); u=v[:,0]%len(E.UES); ref=np.array(sorted(D[base(k)]),float); df=v[:,1:]-ref[:,1:]; c=ci(v[:,1],u); cd=ci(df[:,0],u); cr=ci(df[:,1],u)
        out.append(list(k)+[len(v)]+[round(x,3) for x in (*v[:,1:].mean(0),*c,df[:,0].mean(),*cd,df[:,1].mean(),*cr)]+[int((abs(df[:,0])>1e-9).sum())])
    out.sort(key=lambda r:(str(r[0]) if isinstance(r[0],str) else r[0],r[1]))
    E.save(name,[col,"copies","rule","requests","mean_h","rejected_attempts","within24h_pct","ue_energy_J","mean_h_lo","mean_h_hi","diff_h","diff_h_lo","diff_h_hi","diff_rejects","diff_rejects_lo","diff_rejects_hi","requests_with_other_delay"],out); return out
def main():
    t0=time.time(); ctx=mp.get_context("fork"); n=os.cpu_count()
    with ctx.Pool(n) as p: pls.update(p.map(E.build,["K5","K10","K25","K25-3gs"],chunksize=1))
    jobs=[("position",d) for d in (0,25,100,300)]+[("ablation",c) for c in pls]+[("load",(c,r,t,500+s)) for r in (.95,.4) for c in ("K25","K5") for t in (1,0) for s in range(P["seeds"])]
    ab,po,ld=[],[],{}
    with ctx.Pool(n,maxtasksperchild=4) as p:
        for k,v in p.imap_unordered(go,jobs,chunksize=1):
            if k=="ablation": ab+=v
            elif k=="position": po+=v
            else: ld[v[0]]=v[1:]
            print(k,"%.0f s"%(time.time()-t0),flush=True)
    head=["copies","rule","request","mean_h","rejected_attempts","within24h_pct","ue_energy_J"]; E.save("ablation_requests.csv",["constellation"]+head,ab); E.save("position_requests.csv",["error_km"]+head,po)
    A1=summary("ablation_timer_list.csv",ab,lambda k:(k[0],k[1],"timer+list"),"constellation"); A2=summary("position_error.csv",po,lambda k:(0,k[1],k[2]),"error_km")
    rows=[]
    for c in ("K25","K5"):
        for r in (.4,.95):
            for t in (1,0):
                v=[ld[(c,r,t,500+s)] for s in range(P["seeds"])]; d,e,l=(np.concatenate([x[i] for x in v]) for i in range(3)); w=[100*(x[0]<=24).mean() for x in v]
                rows.append([c,r,"timer+list" if t else "list only",len(d)]+[round(x,3) for x in (d.mean(),100*(d<=24).mean(),min(w),max(w),e.mean(),l.mean())])
    E.save("ablation_load.csv",["constellation","load","rule","attaches","mean_h","within24h_pct","within24h_seed_min","within24h_seed_max","rejected_attempts","unanswered_attempts"],rows)
    for T in (A1,A2,rows):
        for r in T: print(*r,sep="|")
    print("done in %.0f s"%(time.time()-t0))
if __name__=="__main__": main()
