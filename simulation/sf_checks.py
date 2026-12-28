"""Further checks with the settings of the paper (params.json; 300 requests, 200 planning and 100 scoring scenarios; three seeds under load).
carry:   every satellite that rejects the UE also carries its request to the ground and gets AVs there (Section III-A), with and without a list.
success: proposed rule against next over the UE for several pass success probabilities. channel: next over the UE on the 3GPP channel.
load:    adapted rules with two and four satellites. flood: copy to all with a lifetime, latest first, and without UEs known to be attached.
Usage: python sf_checks.py GROUP...   with groups carry success channel load flood, and two and cap in calls of their own (after sf_experiments.py; writes checks_*.csv)"""
import csv, multiprocessing as mp, os, sys, time
import numpy as np
import sfattach as A, sf_experiments as E, sfrules as Q, sf_steady as ST, sfjoint as J, sf_ablation as B, sf_channel as C
H=E.H; P=E.P; PS,PF=E.PS,E.PF; NQ=300; pls={}; nu=len(E.UES); SEEDS=[500+s for s in range(P["seeds"])]
def one(r,S,listed,carry,ok,b):
    """One loss scenario. ok[j]: (start, end) of the contacts of j that work; b: pass works. Returns delay, rejects, lost attempts, satellites loaded by then, and satellites that get AVs in the end."""
    def first(j,t,new):                                      # new: the request is taken on board at t, so the contact must start later
        c=ok[j]; k=np.searchsorted(c[:,0],t) if new else np.searchsorted(c[:,1],t,side="right"); return max(c[k,0],t) if k<len(c) else np.inf
    av=np.full(r.N,np.inf); g=first(r.i,0.,True); asked=np.zeros(r.N,bool); asked[r.i]=True
    for j in S: av[j]=g if j==r.i else first(j,g,False)
    inS=np.zeros(r.N,bool); inS[list(S)]=True; rej=lost=0; D=r.H
    for q in range(len(r.tq)):
        t,j=r.tq[q],r.jq[q]
        if listed and not inS[j]: continue
        if not b[q]: lost+=1; continue
        if av[j]<=t: D=t; break
        rej+=1
        if carry and not asked[j]: asked[j]=True; av[j]=min(av[j],first(j,t,True))
    asked[list(S)]=True; return D,rej,lost,(av<=D).sum(),asked.sum()-(not inS[r.i])
def carry(n):
    pl=pls[n]; g=np.random.default_rng(11); rows=[]; raw={}
    for q in range(NQ):
        r=A.Req(pl,q%nu,g.uniform(0,15*86400),H); R,b=r.sample(g,200,PS,PF); X=r.X(R,b); r.sample(g,100,PS,PF); g2=np.random.default_rng((21,q))
        pol=[("same satellite",[r.i],1,0),("first heard, others drop the request",[r.i],0,0),("every rejecting satellite",[r.i],0,1)]
        for nm,S in [("planned %d"%K,A.greedy(X,K)) for K in (1,2,3)]+[("all",list(range(r.N)))]: pol+=[(nm+(", list" if li else ", no list")+(", carry" if ca else ""),S,li,ca) for li in (1,0) for ca in (0,1)]
        o=np.zeros((len(pol),100,5))
        for l in range(100):
            ok=[c[g2.random(len(c))<PF] for c in r.fc]; b=g2.random(len(r.tq))<PS
            for k,(nm,S,li,ca) in enumerate(pol): o[k,l]=one(r,S,li,ca,ok,b)
        for k,p in enumerate(pol):
            rows.append([n,p[0],q,*(o[k].mean(0)*[1/3600,1,1,1,1]),100*(o[k,:,0]<=86400).mean(),0.])
            raw.setdefault(p[0],[]).append(o[k,:,0])
    for x in rows: x[-1]=np.quantile(np.concatenate(raw[x[1]]),.95)/3600
    return rows
def success(ps):
    pl=pls["K25"]; g=np.random.default_rng(11); rows=[]
    for q in range(NQ):
        r=A.Req(pl,q%nu,g.uniform(0,15*86400),H); X=r.X(*r.sample(g,200,ps,PF)); Xe=r.X(*r.sample(g,100,ps,PF))
        for K in (1,2,3): rows.append([ps,K,q]+[Xe[:,S].min(1).mean()/3600 for S in (A.greedy(X,K),Q.choose("next",K,r.fc,r.N,r.i,r.tq,r.jq,H))])
    return rows
def channel(ch):
    pl=C.plans[25]; g=np.random.default_rng(11); rows=[]     # same draws as sf_channel.case
    for q in range(NQ):
        r=C.Req(pl,q%nu,g.uniform(0,15*86400),H); p=C.psucc(ch,r.eq); X=r.X(*r.draw(g,200,p)); Re,be=r.draw(g,100,p)
        for nm,S in [("proposed %d"%K,A.greedy(X,K)) for K in (1,2)]+[("next %d"%K,Q.choose("next",K,r.fc,r.N,r.i,r.tq,r.jq,H)) for K in (1,2)]+[("same 1",[r.i])]:
            x,e,l=A.run_timer(r,Re,be,S,0,True,False); rows.append([ch,nm,q,x.mean()/3600,(1+e.mean()+l.mean())*B.TRY+B.FIN+B.en["ue_psm_w"]*x.mean()])
    return rows
def load(a):
    rule,K,rho,seed,cap=a; p={**P,"max_satellites":K,"bundles_per_contact_in_simulation":cap}; ST.pls=pls; J.plan_on_satellite=ST.plan0; q="joint-aware"
    if rule!="proposed": ST.RULES["x"]=(rule,K); J.plan_on_satellite=ST.by_rule("x"); q="joint-blind"
    return a,J.simulate(pls["K25"],p,rho,q,seed)
src=open("sfjoint.py").read()
def patch(s,a,b): assert s.count(a)==1,(a,s.count(a)); return s.replace(a,b)
s2=patch(src,"while free[j][n]>0 and que[j]: free[j][n]-=1; upload(que[j].popleft(),j,tau)","""while free[j][n]>0 and que[j]:
            u,born=que[j].pop() if NEWEST else que[j].popleft()
            if tau-born>LIFE or (CANCEL and known[u]<=tau): continue
            free[j][n]-=1; upload(u,j,tau)""")
s2=patch(s2,"que[k].append(u);","que[k].append((u,tau));"); FL={}; exec(s2,FL)
def flood(a):
    life,new,cancel,rho,seed=a; FL.update(LIFE=life*3600.,NEWEST=new,CANCEL=cancel); return a,FL["simulate"](pls["K25"],P,rho,"flood",seed)
def go(x):
    t=time.time(); v=globals()[x[0]](x[1]); print(x,"%.0f s"%(time.time()-t),flush=True); return x[0],v
def jobs(G):
    L=P["loads"]; o=[]
    if "carry" in G: o+=[("carry",n) for n in ("K25","K25-3gs","K10","K5")]
    if "success" in G: o+=[("success",x) for x in (.5,.7,.8,.9,.95)]
    if "channel" in G: o+=[("channel",x) for x in ("constant 0.7","rural","urban")]
    if "load" in G: o+=[("load",(r,4,x,s,2)) for r in ("next","revisit","spray") for x in ((*L,) if r=="next" else (.1,.4,.8)) for s in SEEDS]+[("load",("next",2,x,s,2)) for x in L if x not in (.1,.4,.8) for s in SEEDS]
    if "two" in G: o+=[("load",("proposed",2,x,s,2)) for x in L for s in SEEDS]
    if "cap" in G: o+=[("load",(r,K,.8,500,11)) for r in ("proposed","next") for K in (2,4)]
    if "flood" in G: o+=[("flood",(h,nw,ca,x,s)) for h,nw,ca,XX in ((24,True,False,L),(24,True,True,(.1,.4,.8)),(np.inf,True,True,(.1,.4,.8)),(24,False,True,(.1,.4,.8))) for x in XX for s in SEEDS]
    return sorted(o,key=lambda x:-(x[1][3] if x[0]=="flood" else x[1][2] if x[0]=="load" else 9))
def main(G):
    t0=time.time(); ctx=mp.get_context("fork"); need=[n for n in ("K25","K25-3gs","K10","K5") if n=="K25" or "carry" in G]
    with ctx.Pool(4) as p: pls.update(p.map(E.build,need,chunksize=1))
    if "channel" in G: C.plans.update([C.build(25)])
    out={}
    with ctx.Pool(4,maxtasksperchild=1) as p:
        for k,v in p.imap_unordered(go,jobs(G),chunksize=1): out.setdefault(k,[]).append(v)
    r3=lambda x:[round(float(y),3) for y in x]
    if "carry" in out:
        D={}; T=[]
        for r in sum(out["carry"],[]): D.setdefault((r[0],r[1]),[]).append(r[2:])
        for k,v in sorted(D.items()):
            v=np.array(sorted(v)); m=v.mean(0); T.append([*k,*r3((m[1],*B.ci(v[:,1],v[:,0]%nu),m[2],m[3],m[4],m[5],m[6],m[7],(1+m[2]+m[3])*B.TRY+B.FIN+B.en["ue_psm_w"]*3600*m[1],B.en["sat_tx_w"]*((1+m[2]+m[3])*B.en["try_dl_s"]+B.en["attach_dl_s"])))])
        E.save("checks_carry.csv","case,policy,mean_h,lo,hi,rejected,unanswered,loaded_at_attach,loaded_in_the_end,within24h_pct,p95_h,device_J,sat_transmit_J".split(","),T); E.save("checks_carry_requests.csv","case,policy,request,mean_h,rejected,unanswered,loaded_at_attach,loaded_in_the_end,within24h_pct,p95_all_requests_h".split(","),[r[:3]+r3(r[3:]) for r in sum(out["carry"],[])]); show(T)
    if "success" in out:
        v=np.array(sum(out["success"],[])); T=[]
        for ps in np.unique(v[:,0]):
            for K in (1,2,3): w=v[(v[:,0]==ps)&(v[:,1]==K)]; d=w[:,4]-w[:,3]; T.append([ps,K,*r3((w[:,3].mean(),w[:,4].mean(),d.mean(),*B.ci(d,w[:,2]%nu)))])
        E.save("checks_success.csv","pass_success,copies,proposed_h,next_h,diff_h,lo,hi".split(","),T); show(T)
    if "channel" in out:
        D={}
        for r in sum(out["channel"],[]): D.setdefault((r[0],r[1]),[]).append(r[3:])
        T=[[*k,*r3(np.mean(v,0))] for k,v in sorted(D.items())]; E.save("checks_channel.csv","channel,rule,mean_h,device_J".split(","),T); show(T)
    for nm,f in (("load",lambda a:(a[0],a[1],a[2],a[4])),("flood",lambda a:a[:4])):
        if nm not in out: continue
        D={}
        for a,z in out[nm]: D.setdefault(f(a),[]).append(z)
        T=[]
        for k,Z in sorted(D.items(),key=str):
            m=[z[5]>=P["warmup_days"] for z in Z]; d,e,c,ls,lo=(np.concatenate([z[i][y] for z,y in zip(Z,m)]) for i in range(5)); w=[100*(z[0][y]<=24).mean() for z,y in zip(Z,m)]
            T.append([*k,len(Z),len(d),*r3((d.mean(),np.quantile(d,.95),100*(d<=24).mean(),min(w),max(w),e.mean(),c.mean(),100*(d>=479.99).mean()))])
        name="checks_%s.csv"%(nm if nm!="load" or "load" in G else "cap11" if "cap" in G else "two")
        E.save(name,(["rule","max_satellites","load","bundles_per_contact"] if nm=="load" else ["lifetime_h","latest_first","drop_known_attached","load"])+"seeds,attaches,mean_h,p95_h,within24h_pct,seed_min,seed_max,rejected,copies,never_pct".split(","),T); show(T)
    print("done %.0f s"%(time.time()-t0),flush=True)
def show(T):
    for r in T: print(*r,sep="|",flush=True)
if __name__=="__main__": main(sys.argv[1:])
