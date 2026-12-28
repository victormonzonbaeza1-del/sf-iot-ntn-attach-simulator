
"""Sweep jobs for the pool. Set plans, nue, H before forking."""
import numpy as np, sfattach as A, sfload as LD
plans=None; nue=None; H=None; PS=.7; PF=.9
def job(a):
    nm,rho,(lab,m,K,eta)=a; D=[];C=[];per=[]
    for sd in range(5):
        d,c=LD.load_sim(plans[nm],nue,rho,2,m,ps=PS,K=K,eta=eta,seed=100+sd); D.append(d);C.append(c); per.append((np.quantile(d,.95),100*(d<=24).mean()))
    per=np.array(per); d=np.concatenate(D); c=np.concatenate(C)
    return [nm,rho,lab,len(d),round(d.mean(),2),round(np.quantile(d,.5),2),round(np.quantile(d,.95),2),round(per[:,0].min(),2),round(per[:,0].max(),2),round(100*(d<=24).mean(),1),round(per[:,1].min(),1),round(per[:,1].max(),1),round(c.mean(),2),round(100*(d>=479.99).mean(),2)]
def rep(a):
    nm,ps,pp=a; pl=plans[nm]; g=np.random.default_rng(21); Ks=[k for k in (1,2,3,4,5,6,8,10,16,25) if k<=pl.N]; D={k:[] for k in Ks}
    for q in range(300):
        r=A.Req(pl,q%nue,g.uniform(0,15*86400),H); R,b=r.sample(g,200,pp,PF); X=r.X(R,b); Re,be=r.sample(g,100,ps,PF); Xe=r.X(Re,be); S=A.greedy(X,max(Ks))
        for k in Ks: D[k].append(Xe[:,S[:k]].min(1)/3600)
    out=[]
    for k,v in D.items():
        v=np.concatenate(v); out.append([nm,ps,pp,k,round(v.mean(),2),round(np.quantile(v,.5),2),round(np.quantile(v,.95),2),round(100*(v<=24).mean(),1)])
    return out
