"""Draw additional figures that the paper does not show from the CSV tables. The load figure of the paper comes from sf_figure_load.py."""
import pandas as pd, matplotlib
import matplotlib.pyplot as plt
C={"K25":"Kinéis, 25 satellites","K5":"Kinéis, first launch, 5 satellites"}
def style():
    plt.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":8,"legend.fontsize":7.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"axes.spines.top":False,"axes.spines.right":False,
        "legend.frameon":False,"axes.titlelocation":"left","pdf.fonttype":42,"savefig.bbox":"tight","axes.grid":True,"grid.color":"#E3E3E3","grid.linewidth":.5,"axes.axisbelow":True})
def replication(path):
    d=pd.read_csv("replication_sweep.csv"); d=d[d.pass_success==d.assumed_pass_success]
    f,ax=plt.subplots(1,2,figsize=(3.45,1.95),sharey=True,gridspec_kw={"width_ratios":[1.6,1]},layout="constrained")
    for a,c in zip(ax,C):
        for p,col,m,ls in ((.5,"#B5480A","o","-"),(.7,"#1F5FA8","s","--"),(.9,"#3B3B3B","^",":")):
            q=d[(d.constellation==c)&(d.pass_success==p)]; a.plot(q.K,q.p95_h,color=col,marker=m,ls=ls,ms=4,lw=1.3,label="%.1f"%p)
        a.set_xscale("log",base=2); k=sorted(d[d.constellation==c].K.unique()); k=[x for x in k if x in ((1,2,4,8,16,25) if c=="K25" else (1,2,3,5))]
        a.set_xticks(k,[str(x) for x in k]); a.minorticks_off(); a.set_title(C[c].replace("Kinéis, ","").replace("first launch, ","").capitalize(),loc="left"); a.margins(x=.06)
    ax[0].set_ylim(0,66); ax[0].set_ylabel("95th percentile (h)"); f.supxlabel("Satellites given the UE's vectors, $K$",fontsize=8)
    f.legend(*ax[0].get_legend_handles_labels(),loc="outside upper center",ncols=3,title="Pass success probability",title_fontsize=7.5)
    f.savefig(path); return f
def load(path):
    d=pd.read_csv("load_sweep.csv"); f,ax=plt.subplots(1,2,figsize=(7.0,2.5),sharey=True,layout="constrained")
    for a,c in zip(ax,C):
        for pol,lab,col,m,ls in (("flood","Copy to every satellite","#B5480A","o","-"),("plan1","Planned, 1 copy","#3B3B3B","^",":"),("plan2","Planned, up to 2 copies","#7A5AA6","D","-."),("adaptive","Planned, backups in spare capacity","#1F5FA8","s","--")):
            q=d[(d.constellation==c)&(d.policy==pol)]; y=q.within24h_pct
            a.errorbar(q.rho_single_copy,y,yerr=[(y-q.within24h_seed_min).clip(0),(q.within24h_seed_max-y).clip(0)],color=col,marker=m,ls=ls,ms=4,lw=1.3,elinewidth=.8,capsize=1.5,label=lab)
        a.set_title(C[c],loc="left"); a.set_ylim(0,104); a.set_xlim(0,1); a.set_xlabel("Offered feeder-link load with one copy per UE")
    ax[0].set_ylabel("Attached within 24 h (%)"); f.legend(*ax[0].get_legend_handles_labels(),loc="outside upper center",ncols=4)
    f.savefig(path); return f
def energy(path):
    import json, numpy as np, sf_energy as E
    P=json.load(open("params.json")); d=pd.read_csv("policy_comparison.csv"); d=d[d.constellation=="K25"].set_index("policy"); x=np.geomspace(P["av_bytes"],1e4,60)
    f,a=plt.subplots(figsize=(3.45,2.75),layout="constrained")
    for p,lab,col,ls in (("all satellites, planned timer","All 25 satellites","#B5480A","-"),("planned K=3 + timer + list","Three","#7A5AA6","-."),("planned K=2 + timer + list","Two","#1F5FA8","--"),("planned K=1 + timer + list","One","#3B3B3B","-"),("planned K=1, no timer or list","One, no timer or list","#6B6B6B",":")):
        r=d.loc[[p]]; y=[sum(v.iloc[0] for v in E.energy(r,P["energy"],P["feeder_rate_bit_s"],b,r.satellites_given_AVs)[1:]) for b in x]; a.plot(x,y,color=col,ls=ls,lw=1.4,label=lab)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(10,400); a.set_xticks([100,1000,10000],["100","1k","10k"]); a.set_yticks([10,20,50,100,200],["10","20","50","100","200"]); a.minorticks_off()
    a.set_xlabel("Bundle size (bytes)"); a.set_ylabel("Satellite energy per attach (J)"); f.legend(*a.get_legend_handles_labels(),loc="outside upper center",ncols=2)
    f.savefig(path); return f
def bundle(path):
    d=pd.read_csv("bundle_transport.csv"); d=d[(d.constellation=="K25")&(d.K==2)]
    f,ax=plt.subplots(1,2,figsize=(3.45,2.45),sharey=True,layout="constrained")
    for a,w,t in zip(ax,("av","context"),("72-byte vector","6.6 kB context")):
        for k,lab,col,ls,m in (("ltp","Bundle Protocol over LTP","#1F5FA8","--","s"),("retry","Repeat at next contact","#3B3B3B",":","^"),("once","Send once","#B5480A","-","o")):
            x=d[(d.bundle==w)&(d.transport==k)]; a.plot(100*x.segment_loss,x.within24h_pct,color=col,ls=ls,marker=m,ms=4.5,lw=1.4,label=lab)
        a.set_title(t,loc="left"); a.set_xticks([0,5,10,15,20]); a.set_xlim(-1.2,21.2); a.set_ylim(-4,106)
    ax[0].set_ylabel("Attached within 24 h (%)"); f.supxlabel("Segment loss on the feeder link (%)",fontsize=plt.rcParams["axes.labelsize"])
    f.legend(*ax[0].get_legend_handles_labels(),loc="outside upper center",ncols=2); f.savefig(path); return f
if __name__=="__main__": style(); bundle("fig_bundle.pdf"); energy("fig_energy.pdf"); replication("fig_replication.pdf"); load("fig_load.pdf")
