"""Shadow research only; never changes the live ledger. Current Fineco weekday spreads."""
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import engine_v3 as old
POINT={'USD':.0033,'GBP':.0025,'CHF':.0043}
PCT={c:.003 for c in 'CAD CZK DKK HKD HUF JPY NOK NZD PLN SEK SGD'.split()}
PCT.update({c:.0035 for c in 'AUD CNY MXN ZAR'.split()})
# Exclude currencies with potential account-specific recurring charges until confirmed.
UNIVERSE=sorted((set(POINT)|set(PCT))-{'CHF','JPY','SEK'})
HORIZONS=(5,21,63)
def spread(c,q): return POINT[c] if c in POINT else PCT[c]*q

def net(c,entry,exit,stress=1):
    return (entry-stress*spread(c,entry))/(exit+stress*spread(c,exit))-1

def research(q):
    q=q[UNIVERSE].sort_index(); x=-np.log(q); r=x.diff(); dates=q.index
    fs={f'm{k}':x.diff(k) for k in (5,21,63,126,252)}
    fs['vol']=r.rolling(63).std(); fs['z']=(x-x.rolling(252).mean())/x.rolling(252).std()
    fs['rank']=fs['m63'].rank(axis=1,pct=True); fs['regime']=r.rolling(21).std()/fs['vol']
    a=pd.concat({k:v.stack() for k,v in fs.items()},axis=1).replace([np.inf,-np.inf],np.nan).dropna(); cols=list(a.columns)
    results=[]; latest=[]
    for h in HORIZONS:
        y=(q.shift(-1)/q.shift(-h-1)-1).stack(); data=a.assign(y=y); fitted=None; month=None; records=[]
        for i in range(1000,len(dates)):
            d=dates[i]; key=(d.year,d.month)
            if key!=month:
                tr=data.loc[(data.index.get_level_values(0)<=dates[i-h-1])&(data.index.get_level_values(0)>=d-pd.DateOffset(years=8))].dropna()
                if len(tr)<1000: continue
                fitted=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(tr[cols],tr.y); month=key
            if fitted is None or d not in a.index.get_level_values(0):continue
            t=a.xs(d); p=fitted.predict(t[cols]); m=t.m63.to_numpy()*h/63
            # Adaptive combination based only on previously matured forecast errors.
            past=[z for z in records[-(h+40)*len(UNIVERSE):] if z['i']+h+1<=i and z['actual'] is not None][-500:]
            err=np.array([[ (z['ridge']-z['actual'])**2,(z['momentum']-z['actual'])**2] for z in past]); w=np.array([.5,.5]) if len(err)<50 else 1/(err.mean(axis=0)+1e-8); w=w/w.sum()
            for j,c in enumerate(t.index):
                actual=float(q[c].iloc[i+1]/q[c].iloc[i+h+1]-1) if i+h+1<len(q) and pd.notna(q[c].iloc[i+1]) and pd.notna(q[c].iloc[i+h+1]) else None
                records.append(dict(i=i,date=str(d.date()),currency=c,ridge=float(p[j]),momentum=float(m[j]),forecast=float(w@[p[j],m[j]]),actual=actual,vol=float(t.vol.iloc[j]*np.sqrt(h))))
        frame=pd.DataFrame(records); latest.extend([dict(z,horizon=h) for z in records if z['i']==len(q)-1]);
        for stress in (1,2):
            rows=[]
            for i in range(1000,len(q)-h-1,h+1):
                t=frame[frame.i==i].copy(); picks=[]; excess=0.; corr=r.iloc[max(0,i-62):i+1].corr()
                for z in t.sort_values('forecast',ascending=False).itertuples():
                    c=z.currency; rate=q[c].iloc[i]; cost= -net(c,rate,rate,stress)
                    if z.actual is None or z.forecast<=cost+.02*h/252+.25*z.vol:continue
                    if any(not np.isfinite(corr.loc[c,b]) or abs(corr.loc[c,b])>.75 for b in picks):continue
                    picks.append(c); excess+=.2*(net(c,q[c].iloc[i+1],q[c].iloc[i+h+1],stress)-.02*h/252)
                    if len(picks)==3:break
                rows.append(dict(date=dates[i],excess=excess,active=bool(picks)))
            b=pd.DataFrame(rows); results.append(dict(horizon=h,stress=stress,validation=old.stats(b[(b.date>='2017')&(b.date<'2022')]),monitoring=old.stats(b[b.date>='2022'])))
    return dict(date=str(dates[-1].date()),results=results,forecasts=latest,mode='shadow; no orders')
if __name__=='__main__':
    q=old.fetch(); out=research(q); Path('v4_report.json').write_text(json.dumps(out,allow_nan=False,indent=2)); print(json.dumps(out['results'],indent=2))
