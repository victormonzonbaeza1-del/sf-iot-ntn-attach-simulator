"""Bundle Protocol on the feeder link: attach delay by transport and segment loss, bundle sizes, energy, delivery time and bundle lifetime.
Usage: python sf_bundle.py   (writes bundle_sizes.csv, bundle_transport.csv, bundle_delivery.csv, bundle_lifetime.csv, bundle_validation.csv)"""
import json, multiprocessing as mp, os, time
import numpy as np, pandas as pd
import sfattach as A, sfbundle as B, sfload as LD
P=json.load(open("params.json")); BP=P["bundle_protocol"]; H=P["horizon_days"]*86400.; PS=P["pass_success"]; E=P["energy"]; RATE=P["feeder_rate_bit_s"]
GS=P["ground_stations"]; UES=None; plans={}
SIZES={"av":P["av_bytes"],"context":P["bundle_bytes"]}; KINDS=("once","retry","ltp")
def build(n): return n,A.Plan(A.kineis(P["scenarios"][n][0]),list(GS.values()),UES,P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"])
def transports(kind,what,loss):
    """Request and vector transport. Without LTP the link carries the same encrypted bundle, one segment header left out."""
    return tuple(B.Transport("retry" if kind=="once" and k==0 else kind,len(B.bundle(x)),loss,P,seed=k) for k,x in enumerate((BP["request_bytes"],SIZES[what])))
def attach(a):
    c,kind,what,loss=a; pl=plans[c]; g=np.random.default_rng(31); req,av=transports(kind,what,loss); out={}; dl=[]
    for q in range(200):
        r=A.Req(pl,q%len(pl.sp),g.uniform(0,15*86400),H); R,_,b=B.sample(r,g,200,PS,req,av); Re,Ge,be=B.sample(r,g,100,PS,req,av); X=r.X(R,b)
        if q<100: dl.append(np.stack([np.repeat(Ge,r.N-1),np.delete(Re,r.i,1).ravel()-np.repeat(Ge,r.N-1)],1))
        for K in (1,2,3,r.N):
            S=A.greedy(X,K) if K<r.N else list(range(r.N)); T=A.best_timer(r,R,b,S,True,P["reject_weight_h"]); D,e,f=A.run_timer(r,Re,be,S,T,True,False); out.setdefault(K,[]).append((D/3600,e,f))
    rows=[]
    for K,v in out.items():
        d,e,f=(np.concatenate(x) for x in zip(*v)); tries=1+e.mean()+f.mean()
        rx=K*E["sat_rx_w"]*8*av.up/RATE; rep=K*E["sat_tx_w"]*8*av.down/RATE; tx=E["sat_tx_w"]*(tries*E["try_dl_s"]+E["attach_dl_s"])
        rows.append(dict(constellation=c,transport=kind,bundle=what,segment_loss=loss,K=K,mean_h=d.mean(),p95_h=np.quantile(d,.95),within24h_pct=100*(d<=24).mean(),not_attached_pct=100*(d>=H/3600).mean(),rejected=e.mean(),unanswered=f.mean(),bytes_up_per_copy=av.up,bytes_down_per_copy=av.down,sat_copies_J=rx+rep,satellite_J=rx+rep+tx))
    x=np.concatenate(dl); w=x[:,1]; w=np.where(np.isfinite(w),w,np.inf)/3600
    return rows,dict(constellation=c,transport=kind,bundle=what,segment_loss=loss,request_wait_mean_h=x[np.isfinite(x[:,0]),0].mean()/3600,wait_mean_h=w[np.isfinite(w)].mean(),wait_p95_h=np.quantile(w,.95,method="higher"),wait_p99_h=np.quantile(w,.99,method="higher"),wait_p999_h=np.quantile(w,.999,method="higher"),never_pct=100*(~np.isfinite(w)).mean(),**{"over_%dh_pct"%h:100*(w>h).mean() for h in (1,2,3,6,12,24)})
def check(a):
    """Closed form with p_f = probability that a contact is up, against the simulated Bundle Protocol over LTP."""
    c,what,loss=a; pl=plans[c]; g=np.random.default_rng(77); req,av=transports("ltp",what,loss); rows=[]
    for q in range(12):
        r=A.Req(pl,int(g.integers(len(pl.sp))),g.uniform(0,15*86400),H); R,_,b=B.sample(r,g,20000,PS,req,av); X=r.X(R,b); S=A.greedy(X[:2000],3)
        for K in (1,2,3): d=X[:,S[:K]].min(1); m=r.mean_analytic(S[:K],PS,P["feeder_success"]); rows.append(dict(constellation=c,bundle=what,segment_loss=loss,request=q,K=K,closed_form_mean_h=m/3600,simulated_mean_h=d.mean()/3600,z=(d.mean()-m)/(d.std()/len(d)**.5)))
    return rows
LIFE=(1,3,6,12,24)
def load(a):
    c,rho,lab,kw=a; D=[]; C=[]; per=[]
    for sd in range(P["seeds"]):
        d,k=LD.load_sim(plans[c],len(UES),rho,P["bundles_per_contact_in_simulation"],ps=PS,seed=100+sd,**kw); D.append(d); C.append(k); per.append(100*(d<=24).mean())
    d=np.concatenate(D); return dict(constellation=c,rho_single_copy=rho,policy=lab,mean_h=d.mean(),p95_h=np.quantile(d,.95),within24h_pct=100*(d<=24).mean(),within24h_seed_min=min(per),within24h_seed_max=max(per),copies_per_ue=np.concatenate(C).mean(),not_attached_pct=100*(d>=479.99).mean())
def main():
    global UES,plans
    t0=time.time(); UES=A.remote_ues(P["ue_count"],A.kineis(25),list(GS.values()),P["ue_elevation_mask_deg"],P["gs_elevation_mask_deg"])[0]
    pd.DataFrame([dict(payload=n,payload_bytes=x,bundle_bytes=len(B.bundle(x,False)),encrypted_bundle_bytes=len(B.bundle(x)),on_link_bytes=round(t.up),report_bytes=round(t.down),segments=t.nseg) for n,x in (("request",BP["request_bytes"]),("av",P["av_bytes"]),("four av",4*P["av_bytes"]),("context",P["bundle_bytes"])) for t in [B.Transport("ltp",len(B.bundle(x)),0,P,n=2)]]).to_csv("bundle_sizes.csv",index=False)
    ctx=mp.get_context("fork"); n=os.cpu_count()
    with ctx.Pool(n) as p: plans=dict(p.map(build,P["load_scenarios"]))
    jobs=[(c,k,w,e) for c in P["load_scenarios"] for k in KINDS for w in SIZES for e in BP["segment_loss"]]
    lj=[(c,r,"every satellite, lifetime %d h"%h+(", newest first" if new else ""),dict(mode="flood",life=h*3600.,newest=new)) for c in P["load_scenarios"] for r in P["loads"] if P["scenarios"][c][0]>5 or r>=.05 for h in LIFE for new in (False,True)]
    with ctx.Pool(n) as p: a=p.map_async(attach,jobs,chunksize=1); v=p.map_async(check,[(c,w,e) for c in P["load_scenarios"] for w in SIZES for e in (.01,.2)],chunksize=1); l=p.map(load,lj[::-1],chunksize=1)[::-1]; a=a.get(); v=v.get()
    pd.DataFrame(sum(v,[])).round(4).to_csv("bundle_validation.csv",index=False)
    pd.DataFrame(sum((x[0] for x in a),[])).round(3).to_csv("bundle_transport.csv",index=False); pd.DataFrame([x[1] for x in a]).round(3).to_csv("bundle_delivery.csv",index=False); pd.DataFrame(l).round(3).to_csv("bundle_lifetime.csv",index=False)
    print("done in %.0f s"%(time.time()-t0))
if __name__=="__main__": main()
