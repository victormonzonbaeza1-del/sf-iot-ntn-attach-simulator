"""Satellite choice rules adapted from related work to the first attach. Each one picks K satellites when the request is rejected,
from the contact plan alone and as if no contact or pass failed. These are adaptations of an idea, not the published systems."""
import numpy as np
def nominal(fc,N,i,tq,jq,H):
    """fc[j]: (start, end) of the contacts of j after the request, times from the request. Returns AV arrival and first later pass per satellite."""
    G=fc[i][0,0] if len(fc[i]) else np.inf; R=np.full(N,np.inf); X=np.full(N,float(H))
    for j in range(N):
        c=fc[j]; c=c[c[:,1]>G] if j!=i else c
        if len(c): R[j]=max(c[0,0],G)
        t=tq[(jq==j)&(tq>=R[j])]
        if len(t): X[j]=t[0]
    return R,X
def wait(tq,H):
    """Mean wait for the next pass at a random time of the horizon."""
    e=np.r_[0.,np.sort(tq),H]; return (np.diff(e)**2).sum()/(2*H)
def choose(rule,K,fc,N,i,tq,jq,H):
    if rule=="same": return [i]
    if rule=="revisit":                                     # smallest wait for any satellite of the set, whatever the time of the request
        S=[]
        for _ in range(K):
            v=[np.inf if j in S else wait(tq[np.isin(jq,S+[j])],H) for j in range(N)]; S.append(int(np.argmin(v)))
        return S
    R,X=nominal(fc,N,i,tq,jq,H)
    if rule=="next": return list(np.lexsort((R,X))[:K])     # satellites expected first over the UE with the AVs
    if rule=="spray": return list(np.argsort(R,kind="stable")[:K])   # first K satellites that reach a station after the request is known
    raise ValueError(rule)
