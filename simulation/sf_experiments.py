"""Run every experiment of the multi-satellite S&F attach study and write its CSV tables.
Usage: python sf_experiments.py            (needs numpy and sgp4; about two minutes on four cores)
Files: sfattach.py (orbits, model, planners), sfload.py (finite feeder capacity), sfsweeps.py (sweep jobs)."""
import csv, itertools, json, multiprocessing as mp, os, time
import numpy as np
import sfattach as A, sfsweeps as SW
P=json.load(open("params.json")); PS,PF=P["pass_success"],P["feeder_success"]
H=P["horizon_days"]*86400.; MU=P["reject_weight_h"]                                   # horizon (s); weight of one rejected attempt (h)
GS=P["ground_stations"]; ST={"all":list(GS.values()),"few":[GS[k] for k in P["few_stations"]]}
UES,REMOTE=A.remote_ues(P["ue_count"],A.kineis(25),ST["all"],P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"])
def build(name):
    n,g=P["scenarios"][name]; return name,A.Plan(A.kineis(n),ST[g],UES,P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"])
def validate(a):
    """Closed form against Monte Carlo: largest relative error and z-score over requests and set sizes."""
    name,ps,pf=a; pl=SW.plans[name]; g=np.random.default_rng(5); out=[]
    for q in range(12):
        r=A.Req(pl,int(g.integers(len(UES))),g.uniform(0,15*86400),H); X=r.X(*r.sample(g,60000,ps,pf)); S=A.greedy(X[:2000],r.N)
        for K in sorted({1,2,3,r.N}):
            d=X[:,S[:K]].min(1); m=r.mean_analytic(S[:K],ps,pf); out.append((name,ps,pf,q,K,m/3600,d.mean()/3600,(d.mean()-m)/max(d.std()/len(d)**.5,1e-9)))
    return out
def policies(a):
    name,ps,pf=a; pl=SW.plans[name]; g=np.random.default_rng(11); out={}; gap=[]
    def add(n,D,e,f,k): out.setdefault(n,[]).append(np.stack([D/3600,e,k*np.ones(len(D)),f],1))
    for q in range(300):
        r=A.Req(pl,q%len(UES),g.uniform(0,15*86400),H)
        R,b=r.sample(g,200,ps,pf); X=r.X(R,b); Re,be=r.sample(g,100,ps,pf); al=range(r.N)   # planning and evaluation samples are separate
        add('single satellite (first contact)',*A.run_timer(r,Re,be,[r.i],0,False,False),1)
        add('all satellites, no timer',*A.run_timer(r,Re,be,al,0,False,False),r.N)
        for h in (2,6): add('all satellites, fixed %d h'%h,*A.run_timer(r,Re,be,al,h*3600.,False,True),r.N)
        T=A.best_timer(r,R,b,al,False,MU); add('all satellites, planned timer',*A.run_timer(r,Re,be,al,T,False,False),r.N)
        for K in (1,2,3):
            if K>r.N: continue
            S=A.greedy(X,K); T=A.best_timer(r,R,b,S,True,MU); add('planned K=%d + timer + list'%K,*A.run_timer(r,Re,be,S,T,True,False),K)
            if K==1: add('planned K=1, no timer or list',*A.run_timer(r,Re,be,S,0,False,False),1)
            if K==2: gap.append(X[:,S].min(1).mean()/min(np.minimum(X[:,x],X[:,y]).mean() for x,y in itertools.combinations(al,2))-1)
    res=[]
    for n,v in out.items():
        v=np.concatenate(v); w=v[:,0]
        res.append([name,ps,pf,n,round(w.mean(),2),round(np.quantile(w,.5),2),round(np.quantile(w,.95),2),round(v[:,1].mean(),3),int(v[0,2]),round(100*(w<=24).mean(),1),round(100*(w>=H/3600).mean(),2),round(v[:,3].mean(),3)])
    return res,[name,round(100*np.mean(gap),3),round(100*np.max(gap),2)]
def save(name,head,rows):
    with open(name,'w',newline='') as f: w=csv.writer(f); w.writerow(head); w.writerows(rows)
def main():
    SC=P["scenarios"]; LS=P["load_scenarios"]
    ctx=mp.get_context('fork'); n=os.cpu_count()
    with ctx.Pool(n) as POOL: SW.plans=dict(POOL.map(build,list(SC),chunksize=1))
    SW.nue=len(UES); SW.H=H; SW.PS,SW.PF=PS,PF
    save('scenarios.csv',['scenario','ue_passes_per_day','station_contacts_per_sat_day','feeder_visible_pct','mean_feeder_contact_s','max_online_pass_pct','remote_area_pct'],[[n,round(np.mean([len(x) for x in p.sp])/A.DAYS,1),round(np.mean(p.contacts)/A.DAYS,1),round(100*np.mean([(c[:,1]-c[:,0]).sum() for c in p.fc])/A.DAYS/86400,1),round(np.concatenate([c[:,1]-c[:,0] for c in p.fc]).mean()),round(100*p.online.max(),2),round(100*REMOTE,1)] for n,p in SW.plans.items()])
    modes=(('flood','flood',0,0),('flood-cancel','flood-cancel',0,0),('plan1','plan',1,0),('plan2','plan',2,P["min_gain_h"]),('adaptive','adaptive',P["max_satellites"],P["min_gain_h"]))
    jobs=[(c,r,m) for c in LS for r in P["loads"] if P["scenarios"][c][0]>5 or r>=.05 for m in modes]
    reps=[(c,p,p) for c in LS for p in (.5,.7,.9)]+[("K25",.5,.9),("K25",.9,.5)]
    with ctx.Pool(n) as POOL:
        a=POOL.map_async(policies,[(c,PS,PF) for c in SC],chunksize=1)
        b=POOL.map_async(validate,[(c,p,q) for c in LS for p,q in ((.5,.8),(.7,.9))],chunksize=1)
        c=POOL.map_async(SW.rep,reps,chunksize=1); d=POOL.map(SW.job,jobs[::-1],chunksize=1)[::-1]
        a,b,c=a.get(),sum(b.get(),[]),sum(c.get(),[])
    save('policy_comparison.csv',['constellation','pass_success','feeder_success','policy','mean_h','median_h','p95_h','rejected_attempts','satellites_given_AVs','within24h_pct','unfinished_pct','unanswered_attempts'],sum((x[0] for x in a),[]))
    save('greedy_gap.csv',['constellation','mean_excess_delay_pct','max_excess_delay_pct'],[x[1] for x in a])
    save('model_validation.csv',['constellation','pass_success','feeder_success','request','K','closed_form_mean_h','monte_carlo_mean_h','z'],b)
    save('replication_sweep.csv',['constellation','pass_success','assumed_pass_success','K','mean_h','median_h','p95_h','within24h_pct'],c)
    save('load_sweep.csv',['constellation','rho_single_copy','policy','attaches','mean_h','median_h','p95_h','p95_seed_min','p95_seed_max','within24h_pct','within24h_seed_min','within24h_seed_max','copies_per_ue','unfinished_pct'],d)
if __name__=='__main__':
    t0=time.time(); main(); print('done in %.0f s'%(time.time()-t0))
