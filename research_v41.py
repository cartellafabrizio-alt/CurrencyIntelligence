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

def period_stats(b):
    x=b.excess.to_numpy(float)
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid period returns')
    out=old.stats(b); out['mean']=float(x.mean()); out['status']='insufficient_sample' if len(x)<24 else 'estimated'
    return out

def metrics(rows):
    if not rows: raise ValueError('No observations')
    b=pd.DataFrame(rows); x=b.excess.to_numpy(float); nav=b.nav.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(nav).all(): raise ValueError('Nonfinite results')
    n=len(x); out=old.stats(b)
    out['mean']=float(x.mean()); out['status']='insufficient_sample' if n<24 else 'estimated'
    out['final_eur']=float(nav[-1]); out['return']=float(nav[-1]/10000-1)
    out['drawdown']=float(np.min(nav/np.maximum.accumulate(np.r_[10000.,nav])[1:]-1))
    return out

def simulate(q, frame, h, stress=1, fixed=False, correlated=True):
    dates=q.index; r=-np.log(q).diff(); output={}
    for name,start,end in [('validation','2017','2022'),('monitoring','2022','2100')]:
        cash=10000.; rows=[]; trades=[]; pos={}; entry=None; exit_i=None; base=cash
        for i,d in enumerate(dates):
            if d<pd.Timestamp(start) or d>=pd.Timestamp(end): continue
            if pos and i>=exit_i:
                for c,(qty,paid) in pos.items():
                    rate=q[c].iloc[i]
                    if not np.isfinite(rate): raise ValueError('Missing exit quote '+c)
                    proceeds=qty/rate*(1-.005) if fixed else qty/(rate+stress*spread(c,rate))
                    cash+=proceeds; trades.append({'date':str(d.date()),'currency':c,'pnl':float(proceeds-paid)})
                pos={}; entry=None
            if entry is not None and i==entry[0]:
                base=cash
                for c in entry[1]:
                    rate=q[c].iloc[i]
                    if not np.isfinite(rate): continue
                    paid=base*.2; qty=paid*rate*(1-.005) if fixed else paid*(rate-stress*spread(c,rate))
                    cash-=paid; pos[c]=(qty,paid)
                exit_i=i+h; entry=None
            nav=cash
            for c,(qty,paid) in pos.items():
                rate=q[c].iloc[i]
                if not np.isfinite(rate): raise ValueError('Missing valuation quote '+c)
                nav+=qty/rate*(1-.005) if fixed else qty/(rate+stress*spread(c,rate))
            prev=rows[-1]['nav'] if rows else 10000.
            rows.append({'date':str(d.date()),'nav':float(nav),'excess':float(nav/prev-1-.02/252),'active':bool(pos)})
            if pos or entry is not None or i+h+1>=len(q) or dates[i+h+1]>=pd.Timestamp(end): continue
            t=frame[frame.i==i]; picks=[]; corr=r.iloc[max(0,i-62):i+1].corr()
            for z in t.sort_values('forecast',ascending=False).itertuples():
                c=z.currency; rate=q[c].iloc[i]; cost=1-(1-.005)**2 if fixed else -net(c,rate,rate,stress)
                if not np.isfinite([z.forecast,z.vol,rate]).all() or z.forecast<=cost+.02*h/252+.25*z.vol: continue
                if correlated and any(not np.isfinite(corr.loc[c,b]) or abs(corr.loc[c,b])>.75 for b in picks): continue
                picks.append(c)
                if len(picks)==3: break
            if picks: entry=(i+1,picks)
        if rows:
            m=metrics(rows); n=len(rows); daily=np.array([z['excess'] for z in rows]); sd=daily.std(ddof=1) if n>1 else 0
            m.update(trades=len(trades),annualized=float((m['final_eur']/10000)**(252/n)-1),sharpe=float(daily.mean()/sd*np.sqrt(252)) if sd>0 else None,benchmark_eur=float(10000*1.02**(n/252)),history=rows,operations=trades)
            output[name]=m
    return output

def research(q):
    q=q[UNIVERSE].sort_index(); x=-np.log(q); r=x.diff(); dates=q.index
    fs={f'm{k}':x.diff(k) for k in (5,21,63,126,252)}
    fs['vol']=r.rolling(63).std(); fs['z']=(x-x.rolling(252).mean())/x.rolling(252).std()
    fs['rank']=fs['m63'].rank(axis=1,pct=True); fs['regime']=r.rolling(21).std()/fs['vol']
    a=pd.concat({k:v.stack() for k,v in fs.items()},axis=1).replace([np.inf,-np.inf],np.nan).dropna(); cols=list(a.columns)
    results=[]; latest=[]; portfolios=[]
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
            portfolios.append(dict(model='v4_adaptive',horizon=h,stress=stress,periods=simulate(q,frame,h,stress)))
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
            b=pd.DataFrame(rows); results.append(dict(horizon=h,stress=stress,validation=period_stats(b[(b.date>='2017')&(b.date<'2022')]),monitoring=period_stats(b[b.date>='2022'])))
    # Same universe and calendar for both V3 cost scenarios.
    legacy=old.forecasts(q)
    legacy['i']=legacy.date.map({d:i for i,d in enumerate(dates)})
    for model in old.NAMES:
        f=legacy.assign(forecast=legacy[model])
        for fixed in (True,False):
            portfolios.append(dict(model='v3_'+model,horizon=21,stress=1,cost='fixed' if fixed else 'fineco_assumed',periods=simulate(q,f,21,fixed=fixed,correlated=False)))
    return dict(date=str(dates[-1].date()),results=results,forecasts=latest,portfolios=portfolios,mode='shadow; no orders')
if __name__=='__main__':
    q=old.fetch(); out=research(q); Path('v41_report.json').write_text(json.dumps(out,allow_nan=False,indent=2)); print(json.dumps(out['results'],indent=2))
