"""Draw the load figure of the paper (steady operation, 25 satellites) from steady_rules.csv, checks_load.csv, checks_two.csv and checks_flood.csv."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
def series():
    r=pd.read_csv("steady_rules.csv").rename(columns={"rho_single_copy":"load","within24h_seed_min":"seed_min","within24h_seed_max":"seed_max"}); s=pd.read_csv("steady_sweep.csv").rename(columns={"rho_single_copy":"load","within24h_seed_min":"seed_min","within24h_seed_max":"seed_max"}); s=s[s.constellation=="K25"]
    l=pd.read_csv("checks_load.csv"); t=pd.read_csv("checks_two.csv"); f=pd.read_csv("checks_flood.csv")
    n2=pd.concat([l[(l.rule=="next")&(l.max_satellites==2)],r[r.policy=="rule-next"]]); c=["load","within24h_pct","seed_min","seed_max"]
    d={"Proposed, 4":s[s.policy=="joint-aware"],"Proposed, 2":t,"Next over UE, 4":l[(l.rule=="next")&(l.max_satellites==4)],"Next over UE, 2":n2,"Same satellite, 1":r[r.policy=="rule-same"],"All, 24 h lifetime":f[np.isfinite(f.lifetime_h)&f.latest_first&~f.drop_known_attached],"All, no expiry":s[s.policy=="flood"]}
    return {k:v[c].sort_values("load").reset_index(drop=True) for k,v in d.items()}
STY={"Proposed, 4":("#1F5FA8","s","--",99,"w"),"Proposed, 2":("#1F5FA8","s","-",91.7,None),"Next over UE, 4":("#7A5AA6","D","--",84,"w"),"Next over UE, 2":("#7A5AA6","D","-",75.5,None),"Same satellite, 1":("#3B3B3B","^",":",32,None),"All, 24 h lifetime":("#B5480A","o","-",43,None),"All, no expiry":("#B5480A","o",":",1,"w")}
def draw():
    f,ax=plt.subplots(figsize=(3.45,2.3),layout="constrained")
    for k,q in series().items():
        col,m,ls,y,mfc=STY[k]; v=q.within24h_pct
        ax.errorbar(q.load,v,yerr=[(v-q.seed_min).clip(0),(q.seed_max-v).clip(0)],color=col,marker=m,ls=ls,ms=3.8,mfc=mfc or col,lw=1.2,elinewidth=.8,capsize=1.5)
        ax.text(.83,y,k,color=col,va="center",fontsize=7.5)
    ax.set_xlim(0,1.23); ax.set_ylim(-4,104); ax.set_xticks([0,.2,.4,.6,.8]); ax.set_yticks([0,20,40,60,80,100]); ax.grid(axis="y",color="#E3E3E3",lw=.5); ax.set_axisbelow(True)
    ax.set_xlabel("Offered feeder-link load with one copy per UE"); ax.set_ylabel("Attached within 24 h (%)")
    return f
if __name__=="__main__":
    import sf_figures; sf_figures.style(); draw().savefig("fig_joint.pdf")
