"""Comparison of satellite choice rules, timer guard, UEs on land, planning with the closed form and planning without the UE position.
Usage: python sf_compare.py (after sf_experiments.py; writes compare_policies.csv, compare_position.csv, compare_extra.json)"""
import csv, json, multiprocessing as mp, os, time
import numpy as np
import sfattach as A, sf_experiments as E, sfrules as Q, sf_ablation as B
H=E.H; PS,PF,MU,P=E.PS,E.PF,E.MU,E.P; NQ=300; GUARD=P["timer_guard_s"]; pls={}; nue={}; EXTRA={}
def land_ues(n):
    from global_land_mask import globe
    c=[p for p in A.ue_grid(12000,P["land_ue_seed"]) if globe.is_land(*p)][:1500]; full=A.t; A.t=np.arange(0,10*86400,A.DT)
    try: on=A.Plan(A.kineis(25),E.ST["all"],c,P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"]).online
    finally: A.t=full
    k=np.where(on==0)[0]; return [c[x] for x in k[:n]],len(k)/len(c)
def closed_greedy(r,K):
    S=[]
    for _ in range(K):
        v=[np.inf if j in S else r.mean_analytic(S+[j],PS,PF) for j in range(r.N)]; S.append(int(np.argmin(v)))
    return S
def job(a):
    n,part=a; pl=pls[n]; g=np.random.default_rng(11); rows=[]
    def add(rule,K,q,res): x,e,l=res; rows.append([n,rule,K,q,x.mean()/3600,e.mean(),l.mean()]+[(x<=86400).mean()*100]+[np.quantile(x,.95)/3600]); raw.setdefault((rule,K),[]).append(x)
    raw={}
    for q in range(NQ):
        r=A.Req(pl,q%nue[n],g.uniform(0,15*86400),H); R,b=r.sample(g,200,PS,PF); X=r.X(R,b); Re,be=r.sample(g,100,PS,PF); al=list(range(r.N))
        if part=="closed":
            for K in (1,2): add("closed-form greedy",K,q,A.run_timer(r,Re,be,closed_greedy(r,K),0,True,False))
            continue
        add("same, no list",1,q,A.run_timer(r,Re,be,[r.i],0,False,False))
        for rule in ("same","next","revisit","spray"):
            for K in ((1,) if rule=="same" else (1,2,3)): add(rule,K,q,A.run_timer(r,Re,be,Q.choose(rule,K,r.fc,r.N,r.i,r.tq,r.jq,H),0,True,False))
        for K in (1,2,3):
            S=A.greedy(X,K); T=A.best_timer(r,R,b,S,True,MU); add("proposed, no list",K,q,A.run_timer(r,Re,be,S,0,False,False)); add("proposed, list",K,q,A.run_timer(r,Re,be,S,0,True,False)); add("proposed, list and timer",K,q,A.run_timer(r,Re,be,S,max(0,T-GUARD),True,False))
        T=A.best_timer(r,R,b,al,True,MU); add("all, no timer",r.N,q,A.run_timer(r,Re,be,al,0,True,False)); add("all, timer",r.N,q,A.run_timer(r,Re,be,al,max(0,T-GUARD),True,False)); add("all, fixed 2 h",r.N,q,A.run_timer(r,Re,be,al,7200.,False,True))
    return n,rows,{k:float(np.quantile(np.concatenate(v),.95)/3600) for k,v in raw.items()}
def pos(d): return B.position(d)
def go(j): return j[0],globals()[j[0]](j[1])
def main():
    t0=time.time(); ctx=mp.get_context("fork"); land,share=land_ues(150); EXTRA["land_points"]=len(land); EXTRA["share_of_land_without_overlap"]=share; print("land",len(land),share,flush=True)
    with ctx.Pool(4) as p: pls.update(p.map(E.build,["K5","K10","K25","K25-3gs"],chunksize=1))
    for n in pls: nue[n]=len(E.UES)
    pls["K25-land"]=A.Plan(A.kineis(25),E.ST["all"],land,P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"]); nue["K25-land"]=len(land)
    x=A.ecef(A.kineis(25)[0]); rn=np.linalg.norm(x,axis=1); m=len(x)//2; t=[]                       # cost of the passes of one UE over the 20-day horizon
    for u in E.UES[:20]:
        s=time.perf_counter(); A.passes(x[:m],rn[:m],A.unit(*u),30.); t.append(time.perf_counter()-s)
    s=time.perf_counter(); A.ecef(A.kineis(25)[0]); EXTRA["propagate_one_satellite_40_days_ms"]=1e3*(time.perf_counter()-s); EXTRA["passes_one_ue_25_satellites_ms"]=25e3*float(np.median(t))
    r=A.Req(pls["K25"],0,0.,H); s=time.perf_counter(); closed_greedy(r,2); EXTRA["closed_form_greedy_K2_ms"]=1e3*(time.perf_counter()-s)
    jobs=[("job",(n,"rules")) for n in pls]+[("job",("K25","closed")),("job",("K5","closed")),("pos",900)]; rows=[]; q95={}; po=[]
    with ctx.Pool(4) as p:
        for k,v in p.imap_unordered(go,jobs,chunksize=1):
            if k=="pos": po=v
            else:
                rows+=v[1]
                for kk,z in v[2].items(): q95[(v[0],)+kk]=z
            print(k,"%.0f"%(time.time()-t0),flush=True)
    D={}
    for r in rows: D.setdefault(tuple(r[:3]),[]).append(r[3:])
    out=[]
    for k,v in D.items():
        v=np.array(sorted(v),float); u=v[:,0]%nue[k[0]]; ref=np.array(sorted(D[(k[0],"proposed, list",min(k[2],3))]),float); df=v[:,1]-ref[:,1]; c=B.ci(v[:,1],u); cd=B.ci(df,u); e=1+v[:,2].mean()+v[:,3].mean()
        out.append(list(k)+[round(x,3) for x in (v[:,1].mean(),*c,q95[k],v[:,2].mean(),v[:,3].mean(),v[:,4].mean(),df.mean(),*cd,e*B.TRY+B.FIN+B.en["ue_psm_w"]*3600*v[:,1].mean(),B.en["sat_tx_w"]*(e*B.en["try_dl_s"]+B.en["attach_dl_s"]))])
    out.sort(key=lambda r:r[0]); E.save("compare_policies.csv",["case","rule","copies","mean_h","mean_lo","mean_hi","p95_h","rejected","unanswered","within24h_pct","diff_to_proposed_h","diff_lo","diff_hi","device_J","sat_transmit_J"],out)
    pp={}
    for r in po: pp.setdefault((r[1],r[2]),[]).append(r[4:])
    pr=[[900,*k]+[round(x,3) for x in np.mean(v,0)] for k,v in pp.items()]; E.save("compare_position_900km.csv",["error_km","copies","rule","mean_h","rejected","within24h_pct","ue_energy_J"],pr)
    json.dump(EXTRA,open("compare_extra.json","w"),indent=1); print(EXTRA)
    for r in out+pr: print(*r,sep="|")
if __name__=="__main__": main()
