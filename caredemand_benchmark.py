"""CareDemand-Synth: synthetic multi-channel laboratory contact-centre benchmark.
Generator (make_data), features (build) and models (run_seed). Run: python caredemand_benchmark.py"""

import numpy as np, pandas as pd, os, time, pickle
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
CACHE='.'
START, END = '2024-01-01', '2026-03-31 23:00'
TRAIN_START, TRAIN_END, TEST_START = '2024-01-29', '2025-09-30 23:00', '2025-10-01'
CH = ['phone','email','portal','fax']
hol = set(pd.to_datetime(USFederalHolidayCalendar().holidays(start='2023-12-01', end='2026-06-30')).normalize())
def gauss(h, mu, sd): return np.exp(-0.5*((h-mu)/sd)**2)
def profile(ch, h, wkend):
    h = h + 0.5
    if ch=='phone':
        p = 0.02 + gauss(h,10,1.8) + 0.8*gauss(h,14.5,2.0) + 0.3*gauss(h,18,1.2)
        p = np.where((h<7)|(h>20), 0.02, p)
        if wkend: p = 0.02 + 0.6*gauss(h,11,2.2)
    elif ch=='email':
        p = 0.08 + gauss(h,10,2.5) + 0.7*gauss(h,15,3.0)
        if wkend: p = 0.08 + 0.5*gauss(h,12,3.5)
    elif ch=='portal':
        p = 0.05 + 0.7*gauss(h,9,2.0) + 0.6*gauss(h,13,2.5) + 1.0*gauss(h,20,2.0)
        if wkend: p = 0.05 + 0.8*gauss(h,13,3.0) + 0.8*gauss(h,20,2.0)
    else:
        p = 0.005 + gauss(h,10,2.0) + 0.9*gauss(h,14,2.0)
        p = np.where((h<7)|(h>18), 0.005, p)
        if wkend: p = 0.005 + 0.15*gauss(h,11,2.0)
    return p/np.sum(p)
PARAMS = dict(
  dow_draw=[1.18,1.05,1.0,0.98,0.95,0.30,0.05], inq_w=[0.50,0.35,0.15],
  base={'phone':1300,'email':330,'portal':420,'fax':200},
  kinq={'phone':0.055,'email':0.012,'portal':0.030,'fax':0.004},
  trend={'phone':-0.06,'email':0.03,'portal':0.22,'fax':-0.18},
  fluf={'phone':0.20,'email':0.10,'portal':0.25,'fax':0.05})
def make_data(seed):
    rng = np.random.default_rng(seed)
    days = pd.date_range(START[:10], END[:10], freq='D'); nd=len(days)
    t = np.arange(nd)/365.0; dow = days.dayofweek.values
    is_hol = np.array([d in hol for d in days])
    prev_hol = np.array([((d - pd.Timedelta(days=1)) in hol) or (((d - pd.Timedelta(days=3)) in hol) and d.dayofweek==0) for d in days])
    peak_c = rng.uniform(15, 45); flu=np.zeros(nd)
    for ys in [-365,0,365,730]:
        flu += rng.uniform(0.6,1.0)*gauss(np.arange(nd)-(peak_c+ys),0,28)
    flu = flu/flu.max()
    draws = 20000*np.array(PARAMS['dow_draw'])[dow]*(1+0.04*t)*(1+0.18*flu)
    draws = np.where(is_hol, draws*0.15, draws)
    draws = np.where(prev_hol & ~is_hol, draws*1.25, draws)
    draws = draws*rng.lognormal(0,0.05,nd)
    lagd=np.zeros(nd)
    for l,wl in enumerate(PARAMS['inq_w'],start=1):
        lagd[l:]+=wl*draws[:-l]; lagd[:l]+=wl*draws[0]
    dowf={'phone':[1.20,1.05,1.0,0.98,0.92,0.35,0.15],'email':[1.25,1.05,1.0,0.97,0.93,0.40,0.30],
          'portal':[1.10,1.02,1.0,1.0,0.97,0.75,0.65],'fax':[1.15,1.05,1.0,0.98,0.95,0.12,0.03]}
    outage=np.zeros(nd,bool); outage[rng.choice(nd,size=12,replace=False)]=True
    shared=rng.gamma(80,1/80,nd); lam_day={}
    for c in CH:
        lam=(PARAMS['base'][c]*np.array(dowf[c])[dow]+PARAMS['kinq'][c]*lagd*np.where(dow>=5,0.5,1.0))
        lam=lam*(1+PARAMS['trend'][c]*t)*(1+PARAMS['fluf'][c]*flu)
        lam=np.where(is_hol, lam*(0.25 if c!='portal' else 0.6), lam)
        lam=np.where(prev_hol & ~is_hol, lam*1.15, lam); lam_day[c]=lam
    lam_day['phone']=lam_day['phone']+np.where(outage,0.5*lam_day['portal'],0)
    lam_day['portal']=np.where(outage,0.3*lam_day['portal'],lam_day['portal'])
    hrs=np.arange(24); cols={}
    for c in CH:
        own=rng.gamma(120,1/120,nd)
        P=np.stack([profile(c,hrs,(dow[i]>=5) or is_hol[i]) for i in range(nd)])
        lamh=(lam_day[c]*shared*own)[:,None]*P
        cols[c]=rng.poisson(lamh).ravel()
    ts=(days.values[:,None]+pd.to_timedelta(hrs,'h').values[None,:]).ravel()
    df=pd.DataFrame({'timestamp':pd.to_datetime(ts),**cols})
    daily=pd.DataFrame({'date':days,'specimen_draws':np.round(draws).astype(int),'flu_index':np.round(flu,4),
        'holiday':is_hol.astype(int),'post_holiday':(prev_hol & ~is_hol).astype(int),'portal_outage':outage.astype(int)})
    return df, daily
CAL=['hour','dow','month','t','holiday']
LAGS=['lag24','lag168','lag336','sh4wk','d1','d7','d1_7']
HC=['post_holiday','draw1','draw2','draw3','flu_lag7']
def build(df, daily):
    piv=df.set_index('timestamp'); dly=piv.resample('D').sum(); dl=daily.set_index('date'); out={}
    for c in CH:
        s=piv[c]; f=pd.DataFrame({'timestamp':s.index,'y':s.values})
        f['date']=f.timestamp.dt.normalize(); f['hour']=f.timestamp.dt.hour
        f['dow']=f.date.dt.dayofweek; f['month']=f.date.dt.month; f['t']=(f.date-pd.Timestamp(START)).dt.days
        f['holiday']=dl.loc[f.date,'holiday'].values; f['post_holiday']=dl.loc[f.date,'post_holiday'].values
        f['outage']=dl.loc[f.date,'portal_outage'].values; f['flu']=dl.loc[f.date,'flu_index'].values
        f['lag24']=s.shift(24).values; f['lag168']=s.shift(168).values; f['lag336']=s.shift(336).values
        f['sh4wk']=(s.shift(168)+s.shift(336)+s.shift(504)+s.shift(672)).values/4
        dc=dly[c]; f['d1']=dc.shift(1).reindex(f.date).values; f['d7']=dc.shift(7).reindex(f.date).values
        f['d1_7']=dc.shift(1).rolling(7).mean().reindex(f.date).values
        dr=dl['specimen_draws']
        for l in (1,2,3): f[f'draw{l}']=dr.shift(l).reindex(f.date).values
        f['flu_lag7']=dl['flu_index'].shift(7).reindex(f.date).values
        i=0
        for o in CH:
            if o!=c:
                f[f'xs{i}']=piv[o].shift(24).values; f[f'xs{i+3}']=dly[o].shift(1).reindex(f.date).values; i+=1
        out[c]=f.dropna(subset=['sh4wk','d1_7','draw3','flu_lag7']).reset_index(drop=True)
    return out
def gbm(n=500): return HistGradientBoostingRegressor(loss='poisson',max_iter=n,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40,random_state=0)
def rx(d):
    X=pd.get_dummies(d.hour.astype(str)+'_'+(d.dow>=5).astype(str)).astype(float)
    return pd.concat([X,pd.get_dummies(d.dow.astype(str),prefix='d').astype(float),d[LAGS+['holiday','t']].astype(float)],axis=1)
MODELS={'GBM':CAL+LAGS,'GBM-HC':CAL+LAGS+HC,'GBM-HC -draws':CAL+LAGS+['post_holiday','flu_lag7'],
 'GBM-HC -flu':CAL+LAGS+['post_holiday','draw1','draw2','draw3'],'GBM-HC -postholiday':CAL+LAGS+['draw1','draw2','draw3','flu_lag7']}
XS=[f'xs{i}' for i in range(6)]
def run_seed(seed):
    df,daily=make_data(seed); F=build(df,daily); res={}; JT=[]; JE=[]
    for c in CH:
        f=F[c]; tr=f[(f.timestamp>=TRAIN_START)&(f.timestamp<=TRAIN_END)]; te=f[f.timestamp>=TEST_START].copy()
        R=te[['timestamp','date','hour','dow','y','holiday','post_holiday','outage','flu']].copy()
        R['mase_den']=np.mean(np.abs(tr.y-tr.lag168))
        R['SN-week']=te.lag168.values; R['SN-4wk']=te.sh4wk.values
        Xtr=rx(tr); Xte=rx(te).reindex(columns=Xtr.columns,fill_value=0)
        R['Ridge']=np.clip(make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(Xtr,tr.y).predict(Xte),0,None)
        for nm,cols in MODELS.items(): R[nm]=gbm().fit(tr[cols],tr.y).predict(te[cols])
        a=tr[CAL+LAGS+HC+XS+['y']].copy(); b=te[CAL+LAGS+HC+XS].copy()
        for k in CH: a['ch_'+k]=int(k==c); b['ch_'+k]=int(k==c)
        JT.append(a); JE.append(b); res[c]=R
    JT=pd.concat(JT); jc=[x for x in JT.columns if x!='y']; m=gbm(800).fit(JT[jc],JT.y)
    for c,b in zip(CH,JE): res[c]['GBM-HC-Joint']=m.predict(b[jc])
    return res

if __name__=="__main__":
    res={s:run_seed(s) for s in range(1,6)}
    pickle.dump(res,open("bench_results.pkl","wb"))
