import os as _os
_WS = _os.environ.get('ROBOT_WS') or _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.realpath(__file__)), '../..'))  # 工作區根目錄 (wafer_planner/ 的上一層)
import glob, json, numpy as np, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
L=yaml.CLoader; OUT="v3"; B=f"{_WS}/wafer_planner/results/benchmarks/original_libs"
F=np.load(f"{OUT}/feats.npy",allow_pickle=True).item(); S=json.load(open(f"{OUT}/summary.json"))
V=np.concatenate([np.array(yaml.load(open(f),Loader=L)["states"]) for f in glob.glob(f"{B}/dbastar/*/*_traj.yaml")])
used={"long":set(),"short":set()}
for r in json.load(open(f"{OUT}/usage_per_run.json")):
    for u in r["used"]: k,i=u.split(":"); used[k].add(int(i))
fig,ax=plt.subplots(2,3,figsize=(17,10))
for k,c in (("long","C0"),("short","C1")):
    a=np.array([r["T"] for r in F[k]]); ax[0,0].hist(a,bins=np.arange(0,5.2,0.1),alpha=.6,color=c,label=k)
    d=np.array([r["disp"] for r in F[k]]); ax[0,1].hist(d,bins=60,alpha=.6,color=c,label=k)
ax[0,0].set(title="duration [s] (ref_time_steps x {0.5,1,2})",xlabel="s"); ax[0,0].legend()
ax[0,1].set(title="start-goal displacement [m]",xlabel="m"); ax[0,1].legend()
v0=np.array([r["v0"] for r in F["long"]]); w0=np.array([r["w0"] for r in F["long"]])
ax[0,2].scatter(v0,w0,s=1,alpha=.25,c="gray",label="library start (long 10k)")
ax[0,2].scatter(V[:,3],V[:,4],s=2,alpha=.4,c="C3",label="states on BARN solutions")
ui=sorted(used["long"]); ax[0,2].scatter(v0[ui],w0[ui],s=10,c="C2",label="long prims used in solutions")
vv=np.linspace(-2,2,400); ax[0,2].plot(vv,np.clip(5.886/np.maximum(abs(vv),1e-3),-4,4),"k--",lw=.8); ax[0,2].plot(vv,-np.clip(5.886/np.maximum(abs(vv),1e-3),-4,4),"k--",lw=.8)
ax[0,2].set(title="start (v, w): library vs. what BARN needs",xlabel="v [m/s]",ylabel="w [rad/s]",xlim=(-2.1,2.1),ylim=(-4.2,4.2)); ax[0,2].legend(markerscale=4,fontsize=8,loc="upper right")
for alg,ls in (("dbastar","-o"),("idbastar","--s")):
    for t,c in (("long","C0"),("short","C1"),("mixed","C2")):
        Ns=[500,1000,3000,5000,8000,10000]; fr=[S["usage_per_lib"].get(f"{alg}|{t}|{N}",{"frac":np.nan})["frac"]*100 for N in Ns]
        ax[1,0].plot(Ns,fr,ls,color=c,label=f"{alg} {t}")
ax[1,0].set(xscale="log",yscale="log",title="% of library appearing in any solution (3 maps x 5 reps)",xlabel="N",ylabel="%"); ax[1,0].legend(fontsize=7)
for k,c in (("long","C0"),("short","C1")):
    u=np.load(f"{OUT}/{k}_usable_counts.npy"); ax[1,1].hist(np.log10(u+1),bins=40,alpha=.6,color=c,label=f"{k}: {np.mean(u==0)*100:.0f}% never usable")
ax[1,1].set(title="# sampled BARN states where prim is applicable & collision-free",xlabel="log10(count+1)"); ax[1,1].legend()
for k,c in (("long","C0"),("short","C1")):
    a=np.load(f"{OUT}/{k}_shape_nn.npy"); ax[1,2].hist(a,bins=60,alpha=.6,color=c,label=k)
ax[1,2].set(title="nearest-neighbour shape distance (no near-duplicates)",xlabel="dist"); ax[1,2].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/primitive_stats.png",dpi=110)
