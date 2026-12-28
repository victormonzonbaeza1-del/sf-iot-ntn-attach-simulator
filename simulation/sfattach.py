
"""Multi-satellite store-and-forward (S&F) attach: SGP4 contact plans, analytic model and planners."""
import os
import numpy as np
from datetime import datetime, timezone
from sgp4.api import Satrec, WGS72, jday
RE=6378.137
PLANES=(1,3,5,2,4)                                  # Kineis launch groups in launch order (June 2024 to March 2025)
def tles(path="kineis.tle"):
    if not os.path.exists(path): raise SystemExit("kineis.tle is missing. It is not distributed with this code: see 'Orbital data' in README.md and sf_orbits.py.")
    x=[l.strip() for l in open(path) if l.strip()]; return {x[k]:(x[k+1],x[k+2]) for k in range(0,len(x),3)}
DT=30.0; DAYS=40; MINP=2
JD0,FR0=jday(2026,12,28,0,0,0)
t=np.arange(0,DAYS*86400,DT)
def gmst(jd):
    T=(jd-2451545.0)/36525.0
    s=67310.54841+(876600*3600+8640184.812866)*T+0.093104*T*T-6.2e-6*T**3
    return np.radians((s%86400)/240.0)
def kineis(n):
    """First n satellites in launch order (n is a multiple of 5)."""
    T=tles(); return [Satrec.twoline2rv(*T[k]) for p in PLANES for k in sorted(T) if k.startswith("KINEIS-%d"%p)][:n]
def ecef(sat):
    jd=np.full(len(t),JD0); fr=FR0+t/86400
    e,r,_=sat.sgp4_array(jd,fr); assert (e==0).all()
    g=gmst(JD0+fr); c,s=np.cos(g),np.sin(g)
    return np.stack([c*r[:,0]+s*r[:,1],-s*r[:,0]+c*r[:,1],r[:,2]],1).astype(np.float32)
def unit(lat,lon):
    a,b=np.radians(lat),np.radians(lon); return np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],np.float32)
def passes(xyz,rn,site,el):
    # elevation above mask on a spherical Earth
    dotp=xyz@site; m=(dotp-RE)>np.sin(np.radians(el))*np.sqrt(rn*rn-2*RE*dotp+RE*RE)
    d=np.diff(np.r_[0,m.astype(np.int8),0]); a=np.where(d==1)[0]; b=np.where(d==-1)[0]; k=(b-a)>=MINP
    return a[k]*DT,b[k]*DT
class Plan:
    def __init__(s,sats,gs,ues,el_ue=30.0,el_gs=10.0):
        s.N=len(sats); s.fc=[]; ev=[[] for _ in ues]
        gu=[unit(*g) for g in gs]; uu=[unit(*u) for u in ues]
        for j,sa in enumerate(sats):
            x=ecef(sa); rn=np.linalg.norm(x,axis=1)
            iv=sorted((a,b) for g in gu for a,b in zip(*passes(x,rn,g,el_gs)))
            mg=[]                                   # merge overlapping station visibility
            for a,b in iv:
                if mg and a<=mg[-1][1]: mg[-1][1]=max(b,mg[-1][1])
                else: mg.append([a,b])
            s.fc.append(np.array(mg)); s.contacts=getattr(s,"contacts",[])+[len(iv)]
            for u,v in enumerate(uu):
                a,b=passes(x,rn,v,el_ue); ev[u]+=[(p,q,j) for p,q in zip(a,b)]
        s.sp=[np.array(sorted(e)).reshape(-1,3) for e in ev]
        # share of each UE's passes during which the satellite also has a feeder contact (0 = the UE can only use S&F)
        s.online=np.array([np.mean([bool(len(c)) and any((c[:,0]<q)&(c[:,1]>p)) for p,q,c in ((x[0],x[1],s.fc[int(x[2])]) for x in v)]) if len(v) else 1. for v in s.sp])
    def keep(s,idx): s.sp=[s.sp[k] for k in idx]; s.online=s.online[idx]; return s
class Req:
    """One attach that starts at the first heard pass (time s1) after t0."""
    def __init__(r,plan,u,t0,H):
        sp=plan.sp[u]; k=np.searchsorted(sp[:,0],t0); r.i=int(sp[k,2]); r.s1=sp[k,0]; e1=sp[k,1]; r.H=H; r.N=plan.N
        f=sp[k+1:]; f=f[f[:,0]<=r.s1+H]; r.tq=f[:,0]-r.s1; r.jq=f[:,2].astype(int)
        r.fc=[c[(c[:,1]>e1)&(c[:,0]<=r.s1+H)]-r.s1 for c in plan.fc]          # (start, end); satellite i is never in contact during its pass
    def usable(r,j,g):
        """Times at which satellite j's contacts can first be used after g: their start, or g for one in progress."""
        c=r.fc[j]; return np.maximum(c[c[:,1]>g,0],g)
    def sample(r,rng,L,ps,pf):
        """AV arrival R (L,N) and pass outcomes b (L,Q)."""
        ci=np.r_[r.fc[r.i][:,0],np.inf]; g=ci[np.minimum(rng.geometric(pf,L)-1,len(ci)-1)]
        R=np.empty((L,r.N))
        for j in range(r.N):
            if j==r.i: R[:,j]=g; continue
            k=np.searchsorted(r.fc[j][:,1],g,side='right')+rng.geometric(pf,L)-1; c=np.r_[r.fc[j][:,0],np.inf]
            R[:,j]=np.maximum(c[np.minimum(k,len(c)-1)],g)
        return R,rng.random((L,len(r.tq)))<ps
    def X(r,R,b):
        """Completion time through each satellite alone, truncated at H."""
        ok=b&(r.tq[None]>=R[:,r.jq]); X=np.full((len(R),r.N),r.H)
        for j in range(r.N):
            m=r.jq==j
            if m.any():
                o=ok[:,m]; h=o.any(1); X[h,j]=r.tq[m][o.argmax(1)[h]]
        return X
    def mean_analytic(r,S,ps,pf):
        """E[min(T,H)] from the closed form: mixture over the fetch contact, product over satellites."""
        S=list(S); ci=r.fc[r.i][:,0]; tot=0.; left=1.
        for n,g in enumerate(ci):
            w=pf*(1-pf)**n; left-=w
            surv=np.ones(len(r.tq))
            for j in S:
                m=r.jq==j; tj=r.tq[m]
                if not len(tj): continue
                if j==r.i: rr,pr=np.array([g]),np.array([1.])
                else:
                    c=r.usable(j,g); rr=c; pr=pf*(1-pf)**np.arange(len(c))
                cnt=(np.arange(1,len(tj)+1)[None]-np.searchsorted(tj,rr)[:,None]).clip(0)
                sj=(pr[:,None]*(1-ps)**cnt).sum(0)+(1-pr.sum())
                k=np.searchsorted(tj,r.tq,side='right'); surv*=np.r_[1.,sj][k]
            edges=np.r_[0.,r.tq,r.H]; tot+=w*(np.diff(edges)*np.r_[1.,surv]).sum()
            if left<1e-9: break
        return tot+left*r.H
def greedy(X,K):
    S=[]; cur=np.full(len(X),np.inf)
    for _ in range(min(K,X.shape[1])):
        m=np.minimum(cur[:,None],X).mean(0); m[S]=np.inf; j=int(m.argmin()); S.append(j); cur=np.minimum(cur,X[:,j])
    return S
def run_timer(r,R,b,S,T,listed,rearm):
    """Completion time, rejected attempts and unanswered (lost) attempts. After expiry the UE tries every heard pass (listed: only satellites in S).
    rearm: a reject restarts the same timer T; otherwise the UE retries at the next pass."""
    inS=np.zeros(r.N,bool); inS[list(S)]=True; has=inS[r.jq]&(r.tq[None]>=R[:,r.jq])
    use=b&(inS[r.jq][None] if listed else True)
    if not rearm:
        att=use&(r.tq[None]>=T); ok=att&has; h=ok.any(1); k=np.where(h,ok.argmax(1),len(r.tq))
        before=np.arange(len(r.tq))[None]<k[:,None]; rej=(att&~has&before).sum(1)
        mon=(inS[r.jq] if listed else np.ones(len(r.jq),bool))&(r.tq>=T); return np.where(h,r.tq[np.minimum(k,len(r.tq)-1)],r.H),rej,(mon[None]&~b&before).sum(1)
    D=np.full(len(R),r.H); rej=np.zeros(len(R)); lost=np.zeros(len(R)); mon=inS[r.jq] if listed else np.ones(len(r.jq),bool)
    for l in range(len(R)):
        g=T
        for q in np.where(mon)[0]:
            if r.tq[q]<g: continue
            if not b[l,q]: lost[l]+=1; continue
            if has[l,q]: D[l]=r.tq[q]; break
            rej[l]+=1; g=r.tq[q]+T
    return D,rej,lost
def best_timer(r,R,b,S,listed,mu):
    """Best timer (s) for the cost mean delay (h) + mu (h) * mean rejected attempts. The cost only changes at pass starts,
    so one backward sweep over the passes gives the cost of every candidate."""
    inS=np.zeros(r.N,bool); inS[list(S)]=True; q=inS[r.jq] if listed else np.ones(len(r.jq),bool)
    tq=r.tq[q]; M=len(tq)
    if M==0: return 0.
    has=inS[r.jq[q]]&(tq>=R[:,r.jq[q]]); w=b[:,q]
    nxt=np.minimum.accumulate(np.where(w&has,np.arange(M),M)[:,::-1],1)[:,::-1]
    C=np.concatenate([np.zeros((len(b),1),int),np.cumsum(w&~has,1)],1)
    J=np.r_[tq,r.H][nxt].mean(0)/3600+mu*(np.take_along_axis(C,nxt,1)-C[:,:-1]).mean(0)
    return tq[np.where(J<=J.min()+1e-9)[0][-1]]
def ue_grid(n,seed=1):
    g=np.random.default_rng(seed); s=np.sin(np.radians(60))
    return list(zip(np.degrees(np.arcsin(g.uniform(-s,s,n))),g.uniform(-180,180,n)))
def remote_ues(n,sats,gs,el_ue,el_gs,seed=1,cand=900,days=10):
    """n points, uniform by area between 60S and 60N, where no satellite ever sees a station during a usable pass.
    Returns the points and the share of all candidate points that qualify."""
    global t
    full=t; t=np.arange(0,days*86400,DT); c=ue_grid(cand,seed)
    try: on=Plan(sats,gs,c,el_ue,el_gs).online
    finally: t=full
    ok=np.where(on==0)[0]; assert len(ok)>=n,len(ok); return [c[k] for k in ok[:n]],len(ok)/cand
