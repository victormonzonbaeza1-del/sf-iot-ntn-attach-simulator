"""Pass success that depends on elevation, from the 3GPP channel of TR 38.811 (v15.3), against the constant 0.7 of the other experiments.
A pass works if the link holds at its highest elevation. The link is dimensioned to close in line of sight at the device mask (30 deg)
with a 3 dB margin; a higher pass gains the difference in free-space loss. Line-of-sight probability, shadow fading and clutter loss
(S band) are taken at the nearest reference elevation. Usage: python sf_channel.py (after sf_experiments.py; writes channel_*.csv)"""
import json, math, multiprocessing as mp, os, time
import numpy as np, pandas as pd
import sfattach as A, sf_experiments as E, sf_energy as EN
P=E.P; PF=E.PF; H=E.H; MU=E.MU; MASK=P["ue_elevation_mask_deg"]; MARGIN=3.0; ALT=650.0
# TR 38.811 Tables 6.6.1-1, 6.6.2-2 and 6.6.2-3, S band, 10 to 90 deg: P(LOS) %, sigma LOS, sigma NLOS, clutter loss NLOS (dB)
TAB={"rural":np.array([[78.2,86.9,91.9,92.9,93.5,94.0,94.9,95.2,99.8],[1.79,1.14,1.14,.92,1.42,1.56,.85,.72,.72],[8.93,9.08,8.78,10.25,10.56,10.74,10.17,11.52,11.52],[19.52,18.17,18.42,18.28,18.63,17.68,16.50,16.30,16.30]]),
     "urban":np.array([[24.6,38.6,49.3,61.3,72.6,80.5,91.9,96.8,99.2],[4.]*9,[6.]*9,[34.3,30.9,29.0,27.7,26.8,26.2,25.8,25.5,25.5]])}
Phi=np.vectorize(lambda x:.5*math.erfc(-x/2**.5))
def slant(e):
    s=np.sin(np.radians(e)); return np.sqrt((A.RE*s)**2+ALT**2+2*ALT*A.RE)-A.RE*s
def psucc(env,el,margin=MARGIN):
    el=np.asarray(el,float)
    if env=="constant 0.7": return np.full(el.shape,.7)
    k=np.clip(np.rint(el/10).astype(int),1,9)-1; L,sl,sn,cl=TAB[env][:,k]; m=margin+20*np.log10(slant(MASK)/slant(el))
    return L/100*Phi(m/sl)+(1-L/100)*Phi((m-cl)/sn)
plans={}
def build(n):
    pl=A.Plan(A.kineis(n),E.ST["all"],E.UES,MASK,P["gs_elevation_mask_deg"]); pl.el=[np.zeros(len(s)) for s in pl.sp]
    for j,sa in enumerate(A.kineis(n)):
        x=A.ecef(sa); rn=np.linalg.norm(x,axis=1)
        for u,site in enumerate(E.UES):
            d=x@A.unit(*site); s=(d-A.RE)/np.sqrt(rn*rn-2*A.RE*d+A.RE**2)
            for q in np.where(pl.sp[u][:,2]==j)[0]: a,b=(pl.sp[u][q,:2]/A.DT).astype(int); pl.el[u][q]=np.degrees(np.arcsin(min(1.,float(s[a:b].max()))))
    return n,pl
class Req(A.Req):
    def __init__(r,plan,u,t0,H):
        super().__init__(plan,u,t0,H); k=np.searchsorted(plan.sp[u][:,0],t0); r.eq=plan.el[u][k+1:][:len(r.tq)]
    def draw(r,rng,L,p):
        R,_=super().sample(np.random.default_rng(rng.integers(2**31)),L,.5,PF); return R,rng.random((L,len(r.tq)))<p[None]
def closed(r,S,p):
    """Closed form with one success probability per pass."""
    ci=r.fc[r.i][:,0]; tot=0.; left=1.; edges=np.r_[0.,r.tq,r.H]
    for n,g in enumerate(ci):
        w=PF*(1-PF)**n; left-=w; surv=np.ones(len(r.tq))
        for j in S:
            m=r.jq==j; tj=r.tq[m]; C=np.r_[0.,np.cumsum(np.log1p(-np.minimum(p[m],1-1e-12)))]
            if not len(tj): continue
            c,pr=(np.array([g]),np.array([1.])) if j==r.i else (r.usable(j,g),None)
            if pr is None: pr=PF*(1-PF)**np.arange(len(c))
            a=np.searchsorted(tj,c); i=np.arange(1,len(tj)+1)[None]
            sj=(pr[:,None]*np.exp(np.minimum(C[i]-C[a][:,None],0.))).sum(0)+(1-pr.sum()); surv*=np.r_[1.,sj][np.searchsorted(tj,r.tq,side='right')]
        tot+=w*(np.diff(edges)*np.r_[1.,surv]).sum()
        if left<1e-9: break
    return tot+left*r.H
def case(a):
    n,true,plan=a; pl=plans[n]; g=np.random.default_rng(11); out={}; z=[]; ps=[]
    def add(name,D,e,f,k): out.setdefault(name,[]).append(np.stack([D/3600,e,f,k*np.ones(len(D))],1))
    for q in range(300):
        r=Req(pl,q%len(E.UES),g.uniform(0,15*86400),H); pt=psucc(true,r.eq); ps.append(pt.mean())
        R,b=r.draw(g,200,psucc(plan,r.eq)); X=r.X(R,b); Re,be=r.draw(g,100,pt); al=range(r.N)
        add('first heard, no timer or list',*A.run_timer(r,Re,be,[r.i],0,False,False),1)
        for K in (1,2,3):
            S=A.greedy(X,K); T=A.best_timer(r,R,b,S,True,MU); add('planned K=%d, timer and list'%K,*A.run_timer(r,Re,be,S,T,True,False),K)
            if K==1: add('planned K=1, no timer or list',*A.run_timer(r,Re,be,S,0,False,False),1)
            if q<12 and true==plan:
                d=r.X(*r.draw(np.random.default_rng(900+q),30000,pt))[:,S].min(1); m=closed(r,S,pt); z.append([n,true,q,K,m/3600,d.mean()/3600,(d.mean()-m)/max(d.std()/len(d)**.5,1e-9)])
        T=A.best_timer(r,R,b,al,False,MU); add('all satellites, planned timer',*A.run_timer(r,Re,be,al,T,False,False),r.N)
    rows=[]
    for k,v in out.items():
        v=np.concatenate(v); w=v[:,0]; rows.append([n,true,plan,round(float(np.mean(ps)),3),k,int(v[0,3]),w.mean(),np.quantile(w,.95),v[:,1].mean(),v[:,2].mean(),100*(w<=24).mean()])
    return rows,z
def main():
    ctx=mp.get_context('fork')
    with ctx.Pool(2) as p: plans.update(dict(p.map(build,(25,5))))
    jobs=[(n,t,p) for n in (25,5) for t,p in (("constant 0.7",)*2,("rural",)*2,("urban",)*2,("rural","constant 0.7"),("urban","constant 0.7"))]
    with ctx.Pool(4) as p: res=p.map(case,jobs,chunksize=1)
    d=pd.DataFrame(sum((x[0] for x in res),[]),columns=['satellites','true_channel','planned_channel','mean_pass_success','policy','satellites_given_AVs','mean_h','p95_h','rejected_attempts','unanswered_attempts','within24h_pct'])
    for nm,b in (("av",P["av_bytes"]),("context",P["bundle_bytes"])):
        ue,rx,tx=EN.energy(d,P["energy"],P["feeder_rate_bit_s"],b,d.satellites_given_AVs); d["device_J"]=ue; d["satellite_J_"+nm]=rx+tx
    d.round(3).to_csv('channel_policies.csv',index=False)
    pd.DataFrame(sum((x[1] for x in res),[]),columns=['satellites','channel','request','K','closed_form_h','monte_carlo_h','z']).to_csv('channel_validation.csv',index=False)
    e=np.arange(30,91,10); pd.DataFrame({'elevation_deg':e,'rural':psucc('rural',e).round(3),'urban':psucc('urban',e).round(3)}).to_csv('channel_success.csv',index=False)
if __name__=='__main__':
    t0=time.time(); main(); print('done in %.0f s'%(time.time()-t0))
