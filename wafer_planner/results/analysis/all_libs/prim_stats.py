import yaml,numpy as np,glob
def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
for L in ['long','short','mixed','distmatch','distmatch_quota_b0','distmatch_quota_d0.6_b0','dmsplit_quota_d0.6_b0']:
    P=[]
    for f in sorted(glob.glob(f'{L}.bin.p*.yaml')): P+=yaml.load(open(f),yaml.CSafeLoader)
    S=[np.array(p['states'],float) for p in P]
    T=np.array([(len(s)-1)*.1 for s in S]);D=np.array([np.hypot(*(s[-1]-s[0])[:2]) for s in S])
    LEN=np.array([np.hypot(*np.diff(s[:,:2],axis=0).T).sum() for s in S])
    g=np.array([(np.diff(np.sign(s[:,3][np.abs(s[:,3])>.05]))!=0).any() for s in S])
    A=[np.array(p['actions'],float) for p in P]
    jl=np.array([np.sqrt((np.diff(a[:,0])**2).mean())/.1 if len(a)>1 else np.nan for a in A]); ja=np.array([np.sqrt((np.diff(a[:,1])**2).mean())/.1 if len(a)>1 else np.nan for a in A])
    v0=np.array([s[0,3] for s in S]);w0=np.array([s[0,4] for s in S])
    cells=len(set(zip(np.round(v0/.4),np.round(w0/.8))))
    rest=((abs(v0)<.05)&(abs(w0)<.1)).mean(); r1=np.mean([(abs(s[-1,3])<.05)&(abs(s[-1,4])<.1) for s in S])
    print(L,len(S),'T',np.percentile(T,[10,50,90]).round(2),'D',round(np.median(D),2),'straight',round(np.median(D/np.maximum(LEN,1e-6)),2),'meanv',round(np.median(D/T),2),'gear',round(g.mean(),3),'|v0| |w0|',round(np.median(abs(v0)),2),round(np.median(abs(w0)),2),'rest s/e',round(rest,3),round(r1,3),'cells',cells,'rev start',round((v0<-.05).mean(),2),'jerk',round(np.nanmedian(jl),1),round(np.nanmedian(ja),1))
