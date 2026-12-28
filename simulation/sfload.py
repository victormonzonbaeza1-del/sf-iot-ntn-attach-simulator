
"""Load sweep: attaches share feeder contacts of finite capacity."""
import numpy as np, collections
def load_sim(pl,nue,rho,cap,mode,ps=.7,seed=3,K=2,eta=1.0,days=1,life=np.inf,newest=False):
    """Each feeder contact carries at most `cap` UE bundles. rho = offered load with one copy per UE.
    modes: flood (FIFO to all), flood-cancel (drops UEs already known to be attached), plan (reserve up to K slots),
    life: copies that waited longer than this many seconds are dropped (bundle lifetime); newest: flood sends the newest copy first.
    adaptive (reserve one slot; backups use only slots that no reservation needs, newest attach first)."""
    N=pl.N; g=np.random.default_rng(seed); W=days*86400.; Hc=20*86400.
    ncon=sum((c[:,0]<W).sum() for c in pl.fc); U=max(30,int(rho*ncon*cap)); rq=[]
    for u in range(U):
        k=g.integers(nue); sp=pl.sp[k]; q=np.searchsorted(sp[:,0],g.uniform(0,W)); i=int(sp[q,2]); s1,e1=sp[q,0],sp[q,1]
        f=sp[q+1:]; f=f[f[:,0]<=s1+Hc]; ok=g.random(len(f))<ps
        rq.append((i,s1,np.searchsorted(pl.fc[i][:,0],e1),[f[f[:,2]==j,0] for j in range(N)],[ok[f[:,2]==j] for j in range(N)]))
    T=np.full(U,np.inf); known=np.full(U,np.inf); copies=np.zeros(U)
    def upload(u,j,tau):
        copies[u]+=1; i,s1,_,P,O=rq[u]; a=np.searchsorted(P[j],tau); h=np.where(O[j][a:])[0]
        if len(h) and P[j][a+h[0]]<T[u]:
            T[u]=x=P[j][a+h[0]]; c=pl.fc[j][:,0]; n=np.searchsorted(c,x); known[u]=c[n] if n<len(c) else np.inf
    arr=collections.defaultdict(list)
    for u,r in enumerate(rq): arr[(r[0],r[2])].append(u)
    def live(k,tau): return np.searchsorted(pl.fc[k][:,1],tau,side='right')       # first contact usable after tau (all contacts work here)
    def drain(j,n,tau):
        q=que[j]
        while q and free[j][n]>0:
            u,born=q.pop() if newest else q.popleft()
            if tau-born>life: continue
            if mode=='flood-cancel' and known[u]<=tau: continue
            upload(u,j,tau); free[j][n]-=1
    ev=sorted((pl.fc[j][n,0],j,n) for j in range(N) for n in range(len(pl.fc[j])))
    que=[collections.deque() for _ in range(N)]; back=[[] for _ in range(N)]
    free=[np.full(len(c),cap) for c in pl.fc]; resv=collections.defaultdict(list)
    for tau,j,n in ev:
        if tau>W+21*86400: break
        for u in arr.get((j,n),()):
            i,s1,_,P,O=rq[u]
            if mode.startswith('flood'):
                for k in range(N):
                    que[k].append((u,tau)); m=live(k,tau)
                    if k!=j and m<len(pl.fc[k]) and pl.fc[k][m,0]<=tau: drain(k,m,tau)
                continue
            tt=np.concatenate(P); jj=np.repeat(np.arange(N),[len(p) for p in P]); o=np.argsort(tt,kind='stable'); tt,jj=tt[o],jj[o]
            slot={}; el=np.zeros((N,len(tt)),bool)
            for k in range(N):
                a=live(k,tau)
                m=np.where(free[k][a:]>0)[0]
                if len(m): slot[k]=a+m[0]; el[k]=(jj==k)&(tt>=max(pl.fc[k][slot[k],0],tau))
            S=[]; cur=np.zeros(len(tt),bool); last=np.inf; ed=np.diff(np.r_[s1,tt,s1+Hc])
            mean=lambda m:(ed*np.r_[1.,np.cumprod(np.where(m,1-ps,1.))]).sum()/3600
            for _ in range(min(K,N)):
                c=[(mean(cur|el[k]),k) for k in slot if k not in S]
                if not c: break
                m,k=min(c)
                if S and last-m<eta: break
                first=not S; S.append(k); cur=cur|el[k]; last=m
                if mode=='adaptive' and not first: back[k].append(u)
                else:
                    free[k][slot[k]]-=1
                    if pl.fc[k][slot[k],0]<=tau: upload(u,k,tau)
                    else: resv[(k,slot[k])].append(u)
        if mode.startswith('flood'):
            drain(j,n,tau)
        else:
            for u in resv.get((j,n),()): upload(u,j,tau)
            if mode=='adaptive':
                while free[j][n]>0 and back[j]:
                    u=back[j].pop()
                    if known[u]<=tau: continue
                    upload(u,j,tau); free[j][n]-=1
    D=np.minimum(T-np.array([r[1] for r in rq]),Hc)/3600
    return D,copies
