"""Joint simulation of feeder capacity, wait timer and satellite list for the S&F attach."""
import collections, zlib
import numpy as np
def fast_timer(tq,b,has,H,mu):
    """Best timer in one backward sweep. tq: passes of listed satellites (s); b: pass works; has: vectors on board. Returns (cost h, timer s)."""
    M=len(tq)
    if M==0: return H/3600,0.
    ok=b&has; nxt=np.minimum.accumulate(np.where(ok,np.arange(M),M)[:,::-1],1)[:,::-1]
    C=np.concatenate([np.zeros((len(b),1),int),np.cumsum(b&~has,1)],1); D=np.r_[tq,H][nxt]
    J=D.mean(0)/3600+mu*(np.take_along_axis(C,nxt,1)-C[:,:-1]).mean(0)
    k=np.where(J<=J.min()+1e-9)[0][-1]; return J[k],tq[k]
def plan_on_satellite(fc,N,i,e1,s1,tq,jq,view,P,rng,H):
    """(timer, list) chosen by the satellite when it rejects. view[j]: contacts of j believed to have a free slot (None: capacity ignored)."""
    L=P["planning_scenarios"]; ps,pf=P["pass_success"],P["feeder_success"]
    st=[c[:,0] for c in fc]; ci=np.r_[st[i][np.searchsorted(st[i],e1):]-s1,np.inf]; G=ci[np.minimum(rng.geometric(pf,L)-1,len(ci)-1)]
    b=rng.random((L,len(tq)))<ps; X=np.full((L,N),H); R=np.empty((L,N))
    for j in range(N):
        c=fc[j] if view is None else fc[j][view[j]>0]
        c=c[c[:,1]>e1]-s1; k=np.searchsorted(c[:,1],G,side="right"); a=np.r_[c[:,0],np.inf]          # first contact still usable at G
        k=np.where((j==i)&(a[np.minimum(k,len(a)-1)]<=G),k,k+rng.geometric(pf,L)-1); R[:,j]=np.maximum(a[np.minimum(k,len(a)-1)],G)
        m=jq==j
        if m.any(): o=b[:,m]&(tq[m]>=R[:,[j]]); h=o.any(1); X[h,j]=tq[m][o.argmax(1)[h]]
    S=[]; cur=np.full(L,H); last=np.inf
    for _ in range(min(P["max_satellites"],N)):
        m=np.minimum(cur[:,None],X).mean(0)/3600; m[S]=np.inf; j=int(m.argmin())
        if S and last-m[j]<P["min_gain_h"]: break
        S.append(j); cur=np.minimum(cur,X[:,j]); last=m[j]
    q=np.isin(jq,S); return fast_timer(tq[q],b[:,q],tq[q]>=R[:,jq[q]],H,P["reject_weight_h"])[1],S
POLICIES=("flood","flood+timer","ground","joint-blind","joint-aware")
def simulate(pl,P,rho,policy,seed):
    """flood: copies to all, UE tries every pass. flood+timer: same with the planned timer. ground: capacity-aware placement, UE tries every pass.
    joint-blind: timer and list chosen on board ignoring load; the ground places within the list. joint-aware: same, but the satellite
    uses the slot bookings that it learned at its last feeder contact. A contact in progress when a request reaches the ground can carry it at once.
    Returns delay (h), rejected attempts, copies sent, list size, unanswered attempts, day of the request."""
    N=pl.N; cap=P["bundles_per_contact_in_simulation"]; ps,pf=P["pass_success"],P["feeder_success"]; H=P["horizon_days"]*86400.; W=P["arrival_days"]*86400.
    FC=pl.fc; fc=[c[:,0] for c in FC]; end=[c[:,1] for c in FC]; g=np.random.default_rng(seed); up=[g.random(len(c))<pf for c in fc]           # one outcome per feeder contact
    U=max(30,int(rho*cap*sum((c<W).sum() for c in fc))); rq=[]
    for u in range(U):
        sp=pl.sp[g.integers(len(pl.sp))]; q=np.searchsorted(sp[:,0],g.uniform(0,W)); s1,e1,i=sp[q]; f=sp[q+1:]; f=f[f[:,0]<=s1+H]
        rq.append((s1,e1,int(i),f[:,0]-s1,f[:,2].astype(int),g.random(len(f))<ps))
    free=[np.full(len(c),cap) for c in fc]; seen=[[f.copy() for f in free] for _ in range(N)]
    th=np.zeros(U); lst=[list(range(N))]*U; av=np.full((U,N),np.inf); T=np.full(U,np.inf); known=np.full(U,np.inf); copies=np.zeros(U)
    ev=[(c,1,j,n) for j in range(N) for n,c in enumerate(fc[j]) if c<=W+H]+[(r[0],0,u,0) for u,r in enumerate(rq)]; ev.sort()
    que=[collections.deque() for _ in range(N)]; back=[[] for _ in range(N)]; booked=collections.defaultdict(list); store=[[] for _ in range(N)]
    def live(j,tau):                                            # first contact usable after tau, skipping one in progress that has failed
        n=np.searchsorted(end[j],tau,side="right"); return n+1 if n<len(fc[j]) and fc[j][n]<=tau and not up[j][n] else n
    def book(u,j,n0,tau):
        m=np.where(free[j][n0:]>0)[0]
        if len(m):
            free[j][n0+m[0]]-=1
            if fc[j][n0+m[0]]<=tau: upload(u,j,tau)
            else: booked[(j,n0+m[0])].append(u)
    def drain(j,n,tau):
        while free[j][n]>0 and que[j]: free[j][n]-=1; upload(que[j].popleft(),j,tau)
    def upload(u,j,tau):
        copies[u]+=1; s1,_,_,tq,jq,b=rq[u]; av[u,j]=min(av[u,j],tau-s1)
        if j in lst[u]:
            h=np.where((jq==j)&b&(tq>=max(av[u,j],th[u])))[0]
            if len(h) and tq[h[0]]<T[u]:
                T[u]=tq[h[0]]; n=np.searchsorted(fc[j],s1+T[u]); m=np.where(up[j][n:])[0]; known[u]=fc[j][n+m[0]] if len(m) else np.inf
    for tau,kind,a,n in ev:
        if kind==0:                                             # first heard pass: the satellite rejects and sets timer and list
            u=a; s1,e1,i,tq,jq,b=rq[u]; store[i].append(u)
            if policy in("flood+timer","joint-blind","joint-aware"):
                r=np.random.default_rng((seed,u)); t,S=plan_on_satellite(FC,N,i,e1,s1,tq,jq,seen[i] if policy=="joint-aware" else None,P,r,H)
                th[u]=max(0.,t-P.get("timer_guard_s",0))        # guard: the UE wakes a little before the planned pass
                if policy!="flood+timer": lst[u]=S
            continue
        j=a
        if not up[j][n]:                                        # failed contact: bookings move to the next free slot of the same satellite
            for u in booked.pop((j,n),()): book(u,j,n+1,tau)
            continue
        new=[u for u in store[j] if rq[u][1]<=tau]; store[j]=[u for u in store[j] if rq[u][1]>tau]
        for u in new:                                           # the request reaches the ground
            if policy.startswith("flood"):
                for k in range(N):
                    que[k].append(u); m=live(k,tau)
                    if k!=j and m<len(fc[k]) and fc[k][m]<=tau: drain(k,m,tau)
                continue
            s1,_,_,tq,jq,b=rq[u]; ed=np.diff(np.r_[0.,tq,H]); C=[]; el={}
            for k in lst[u]:
                n0=live(k,tau); m=np.where(free[k][n0:]>0)[0]
                if len(m): el[k]=(jq==k)&(tq>=max(fc[k][n0+m[0]]-s1,tau-s1,th[u]))
            cur=np.zeros(len(tq),bool); last=np.inf; mean=lambda m:(ed*np.r_[1.,np.cumprod(np.where(m,1-ps,1.))]).sum()/3600
            for _ in range(min(P["max_satellites"],len(el))):
                m,k=min((mean(cur|e),k) for k,e in el.items() if k not in C)
                if C and last-m<P["min_gain_h"] and policy=="ground": break
                if C: back[k].append(u)
                else: book(u,k,live(k,tau),tau)
                C.append(k); cur=cur|el[k]; last=m
        if policy.startswith("flood"):
            drain(j,n,tau)
        else:
            for u in booked.pop((j,n),()): upload(u,j,tau)
            while free[j][n]>0 and back[j]:
                u=back[j].pop()
                if known[u]<=tau: continue
                upload(u,j,tau); free[j][n]-=1
        seen[j]=[f.copy() for f in free]
    rej=np.zeros(U); lost=np.zeros(U)
    for u,(s1,e1,i,tq,jq,b) in enumerate(rq): rej[u]=(b&np.isin(jq,lst[u])&(tq>=th[u])&(tq<min(T[u],H))&(tq<av[u,jq])).sum(); lost[u]=(~b&np.isin(jq,lst[u])&(tq>=th[u])&(tq<min(T[u],H))).sum()
    return np.minimum(T,H)/3600,rej,copies,np.array([len(x) for x in lst]),lost,np.array([r[0] for r in rq])/86400
