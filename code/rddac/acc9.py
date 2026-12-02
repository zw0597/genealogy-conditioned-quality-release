import numpy as np, json, sys
sys.argv=['x','rddac_small.csv']
import exp9_rddac as E
out={}
for g in ['concave','convex']:
    d=E.D0[E.D0.geometry==g].reset_index(drop=True); first=d.rep.values<30
    ref=d[first]; Xr,Xh=E.feats(d,E.PRE,ref),E.feats(d,E.POST,ref); Y=d[E.Q].values
    ro=E.GPc().fit(Xr[first],Y[first]); hf=E.GPc().fit(Xh[first],Y[first])
    te=~first; m1,s1=ro.predict(Xr[te]); m2,s2=hf.predict(Xh[te])
    LO,HI=E.spec(d)
    out[g]=dict(ro_mae=np.abs(Y[te]-m1).mean(0).tolist(), hf_mae=np.abs(Y[te]-m2).mean(0).tolist(),
        ro_cov90=(np.abs(Y[te]-m1)<=1.645*np.sqrt(s1**2+1)).mean(0).tolist(), hf_cov90=(np.abs(Y[te]-m2)<=1.645*np.sqrt(s2**2+1)).mean(0).tolist(),
        temp=[float(d.mean_punch_temp.min()),float(d.mean_punch_temp.max())], temp_rise=float(d.groupby('order').mean_punch_temp.agg(lambda s: s.iloc[-50:].mean()-s.iloc[:50].mean()).mean()),
        LO=LO.tolist(), HI=HI.tolist(), n=len(d), sd_y=Y.std(0).tolist())
    print(g, json.dumps(out[g]))
json.dump(out,open('acc9.json','w'),indent=1)
