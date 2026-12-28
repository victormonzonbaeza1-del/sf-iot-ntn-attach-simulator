"""Energy per completed attach on the device and on the satellites, from the attempt counts in policy_comparison.csv.
All power values and durations are in params.json. Usage: python sf_energy.py (writes energy.csv and energy_sensitivity.csv)"""
import json
import pandas as pd
P=json.load(open("params.json"))
def energy(d,e,rate,size,copies):
    """d needs rejected_attempts, unanswered_attempts, mean_h. The first request is one more rejected attempt."""
    tries=1+d.rejected_attempts+d.unanswered_attempts
    ue=tries*(e["ue_rx_w"]*(e["listen_s"]+e["try_dl_s"])+e["ue_tx_w"]*e["try_tx_s"])+e["ue_rx_w"]*(e["listen_s"]+e["attach_dl_s"])+e["ue_tx_w"]*e["attach_tx_s"]+e["ue_psm_w"]*3600*d.mean_h
    return ue,copies*e["sat_rx_w"]*8*size/rate,e["sat_tx_w"]*(tries*e["try_dl_s"]+e["attach_dl_s"])
def main():
    d=pd.read_csv("policy_comparison.csv"); e=P["energy"]; r=P["feeder_rate_bit_s"]; out=d[["constellation","policy","satellites_given_AVs","mean_h","p95_h","rejected_attempts","unanswered_attempts"]].copy()
    for nm,b in (("av",P["av_bytes"]),("bundle",P["bundle_bytes"])):
        ue,rx,tx=energy(d,e,r,b,d.satellites_given_AVs); out["device_J"]=ue.round(2); out["sat_downlink_J"]=tx.round(2); out["sat_copies_J_"+nm]=rx.round(2); out["satellite_J_"+nm]=(rx+tx).round(2)
    out.to_csv("energy.csv",index=False); S=[]
    k=d[(d.constellation=="K25")&d.policy.isin(["planned K=1 + timer + list","planned K=2 + timer + list","all satellites, planned timer","planned K=1, no timer or list","all satellites, no timer"])]
    T=("listen_s","try_tx_s","try_dl_s","attach_tx_s","attach_dl_s")
    for nm,ch,rt in (("base",{},r),("durations halved",{t:e[t]/2 for t in T},r),("durations doubled",{t:e[t]*2 for t in T},r),("receiver 0.48 W",{"sat_rx_w":.48},r),("uplink 2 Mbit/s",{},2e6)):
        for b in (P["av_bytes"],P["bundle_bytes"]):
            ue,rx,tx=energy(k,{**e,**ch},rt,b,k.satellites_given_AVs)
            S+=[dict(case=nm,bundle_bytes=b,policy=p,device_J=round(u,2),satellite_J=round(s,2)) for p,u,s in zip(k.policy,ue,rx+tx)]
    pd.DataFrame(S).to_csv("energy_sensitivity.csv",index=False)
if __name__=="__main__": main()
