import pickle, pandas as pd, numpy as np
d=pickle.load(open('tubebend.pkl','rb'))
rows=[]; prof=[]; loads=[]
for k in sorted(d, key=lambda s:int(s.split('_')[1])):
    e=d[k]; S=e['bending_setups'].iloc[0]
    A=e['geometry_data_key_characteristics_arc'].copy()
    if A.shape[0] and isinstance(A.iloc[0,0],str) and ',' in A.iloc[0,0]:
        vals=[list(map(float,str(x).split(',')))[:5] for x in A.iloc[:,0]]
        A=pd.DataFrame(vals,columns=['a','Secondary-axis [mm]','Main-axis [mm]','Out-of-roundness [-]','Collapse [mm]'])
    A=A.apply(pd.to_numeric,errors='coerce').dropna(axis=1,how='all').dropna()
    if len(A)<10: 
        print('skip',k,len(A)); continue
    ang=A.iloc[:,0].astype(float).values; oor=A['Out-of-roundness [-]'].astype(float).values
    col=A['Collapse [mm]'].astype(float).values; ma=A['Main-axis [mm]'].astype(float).values; sa=A['Secondary-axis [mm]'].astype(float).values
    # resample arc profile onto 0..44 deg grid
    g=np.arange(0,45,1.0)
    p=np.interp(g,ang,oor); pc=np.interp(g,ang,col)
    ls=e['process_parameters_loads_sensor']
    ls=ls.apply(pd.to_numeric,errors='coerce')
    lf=[ls.iloc[:,j].max() for j in range(1,4)]+[ls.iloc[:,j].mean() for j in range(1,4)]
    mm=e['process_parameters_loads_machine']
    if mm.shape[0]:
        mm=mm.apply(pd.to_numeric,errors='coerce')
        tc=[c for c in mm.columns if 'Torque' in c and 'PRESSURE-DIE_AXIAL' not in c]
        lf+= [mm[c].max() for c in tc]+[mm[c].min() for c in tc]
    else:
        lf+= [np.nan]*18
    rows.append(dict(exp=int(k.split('_')[1]), tube=S['Tube'], arc_end=ang.max(), oor_max=oor.max(), oor_mean=oor.mean(),
        col_min=col.min(), **{c:S[c] for c in S.index if c not in ('Experiment','Tube','Comments')}, comment=S['Comments'],
        **{'L%d'%j:lf[j] for j in range(len(lf))}))
    prof.append(np.concatenate([p,pc]))
R=pd.DataFrame(rows); P=np.array(prof)
R.to_csv('tubebend_summary.csv',index=False); np.save('tubebend_profiles.npy',P)
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(R.shape); print(R.describe().T.round(4))
print(R[['exp','tube','arc_end','oor_max','col_min','Mandrel position','Pressure-die boost','Pressure-die distance','Collet boost']].iloc[::20])
