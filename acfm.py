"""Paper trading only. ECB quotes foreign units per EUR. No broker connection."""
import json, pathlib, urllib.request, datetime, math, time
import numpy as np
import pandas as pd
from engine_v3 import fetch
ROOT=pathlib.Path(__file__).parent; OUT=ROOT/'docs'; H=21
POINT={'USD':.0033,'GBP':.0025}; PCT={'CAD':.003,'CNY':.0035,'MXN':.0035,'ZAR':.0035}
COUNTRY={'USD':'USA','GBP':'GBR','CAD':'CAN','CNY':'CHN','MXN':'MEX','ZAR':'ZAF','EUR':'EMU'}
IND={'inflation':'FP.CPI.TOTL.ZG','growth':'NY.GDP.MKTP.KD.ZG','current':'BN.CAB.XOKA.GD.ZS','fdi':'BX.KLT.DINV.WD.GD.ZS','realrate':'FR.INR.RINR'}
def spread(c,q): return POINT[c] if c in POINT else PCT[c]*q
def net(c,a,b): return (a-spread(c,a))/(b+spread(c,b))-1
# Cache lives inside the existing ledger, already persisted by GitHub Actions.
CACHE_MAX_DAYS=90
MIN_MACRO=2  # Existing entry threshold, also applied to pending purchases.
def macro(state):
    out={}; sources={}; cache=state.setdefault('macro_cache',{})
    now=datetime.datetime.now(datetime.timezone.utc)
    for key,code in IND.items():
        url=f'https://api.worldbank.org/v2/country/{";".join(COUNTRY.values())}/indicator/{code}?format=json&per_page=1000&date=2010:2026'
        error=''; entry=cache.get(key,{})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=25) as f: rows=json.load(f)[1]
                vals={(r['countryiso3code'],int(r['date'])):float(r['value']) for r in rows if r['value'] is not None and math.isfinite(float(r['value']))}
                if not vals: raise ValueError('Empty indicator')
                # Reject incomplete responses that lose previously valid observations.
                old={(c,int(y)) for c,y,v in entry.get('rows',[])}
                if not old.issubset(vals): raise ValueError('Incomplete indicator response')
                entry={'fetched_at':now.isoformat(),'rows':[[c,y,v] for (c,y),v in sorted(vals.items())]}
                cache[key]=entry; out[key]=vals; sources[key]='available'; break
            except Exception as e:
                error=str(e)
                if attempt<2: time.sleep(2**(attempt+1))
        else:
            try:
                age=(now-datetime.datetime.fromisoformat(entry['fetched_at'])).total_seconds()/86400
                if not 0<=age<=CACHE_MAX_DAYS: raise ValueError('Cache expired')
                out[key]={(c,int(y)):float(v) for c,y,v in entry['rows']}
                sources[key]=f'cached {entry["fetched_at"]}; {error}'
            except (KeyError,ValueError,TypeError):
                out[key]={}; sources[key]=f'unavailable; {error}'
    return out,sources

def features(q,mac):
    x=-np.log(q); r=x.diff(); rows=[]
    for c in q:
        f=pd.DataFrame({'momentum':x[c].diff(63),'reversal':x[c].diff(5),'vol':r[c].rolling(63).std()*np.sqrt(H),'relative':x[c].diff(63)-x.diff(63).mean(axis=1),'risk':r.mean(axis=1).rolling(21).std()*np.sqrt(H)})
        for k,vals in mac.items():
            # Conservative two-calendar-year lag; revised data still not point-in-time.
            f[k]=[vals.get((COUNTRY[c],d.year-2),np.nan)-vals.get(('EMU',d.year-2),np.nan) for d in q.index]
        f['currency']=c; f['date']=q.index; rows.append(f.reset_index(drop=True))
    return pd.concat(rows,ignore_index=True)

def fit_predict(train,today,cols):
    # Shrunk linear economic factor model; missing values neutral after scaling.
    a=train[cols].to_numpy(float); b=today[cols].to_numpy(float); y=train.y.to_numpy(float)
    mu=np.array([np.nanmedian(v) if np.isfinite(v).any() else 0 for v in a.T]); sd=np.array([np.nanstd(v) if np.isfinite(v).any() else 1 for v in a.T]); sd=np.where(sd>1e-8,sd,1)
    a=np.nan_to_num((a-mu)/sd).clip(-5,5); b=np.nan_to_num((b-mu)/sd).clip(-5,5)
    # Recent observations receive greater weight; no future labels.
    w=np.exp(-np.log(2)*(train.date.max()-train.date).dt.days.to_numpy()/730); w/=w.sum()
    ym=np.sum(w*y); beta=np.linalg.solve((a.T*w)@a+np.eye(len(cols))*.5,(a.T*w)@(y-ym))
    return ym+b@beta,dict(zip(cols,beta.tolist()))

def run(q,mac,state):
    q=q[list(COUNTRY)[:-1]].dropna().sort_index(); d=q.index[-1]; day=str(d.date()); f=features(q,mac); cols=[c for c in f if c not in ('date','currency')]; today=f[f.date==d].copy()
    if len(q)<800: raise ValueError('Insufficient FX history')
    y=(q.shift(-1)/q.shift(-H-1)-1).stack().rename('y').reset_index(); y.columns=['date','currency','y']; train=f.merge(y,on=['date','currency']); train=train[(train.date<=q.index[-H-2])&(train.date>=d-pd.DateOffset(years=8))].dropna(subset=['y','vol'])
    pred,beta=fit_predict(train,today,cols); rates=q.iloc[-1].to_dict(); s=state
    if s.get('date','')>=day:return s
    # Mature archived forecasts using actual next-reference entry and horizon exit.
    for p in s['forecasts']:
        if 'actual' in p:continue
        i=q.index.searchsorted(pd.Timestamp(p['date'])); j=i+H+1
        if j<len(q):p['actual']=net(p['currency'],q[p['currency']].iloc[i+1],q[p['currency']].iloc[j])
    for c,p in list(s['positions'].items()):
        if day>p['date'] and (q.index.searchsorted(d)-q.index.searchsorted(pd.Timestamp(p['date']))>=H or p['qty']/(rates[c]+spread(c,rates[c]))<.92*p['cost']):
            proceeds=p['qty']/(rates[c]+spread(c,rates[c])); s['cash']+=proceeds; del s['positions'][c]; s['log'].append({'date':day,'action':'VENDI','currency':c,'eur':proceeds,'pnl':proceeds-p['cost']})
    # Pending orders execute only at a later observed reference, never retroactively.
    for c,amount in s.get('pending',{}).items():
        if int(today.loc[today.currency==c,list(mac)].notna().sum(axis=1).iloc[0])>=MIN_MACRO and c not in s['positions'] and len(s['positions'])<3 and s['cash']>=amount:
            s['cash']-=amount; s['positions'][c]={'qty':amount*(rates[c]-spread(c,rates[c])),'cost':amount,'date':day}; s['log'].append({'date':day,'action':'COMPRA','currency':c,'eur':amount})
    nav=s['cash']+sum(p['qty']/(rates[c]+spread(c,rates[c])) for c,p in s['positions'].items()); s['pending']={}; candidates=[]
    for (_,row),p in zip(today.iterrows(),pred):
        c=row.currency; expected=(1+p)*(1+net(c,rates[c],rates[c]))-1; score=expected-.02*H/252-.25*row.vol
        rec={'date':day,'currency':c,'gross':float(p),'net':float(expected),'score':float(score),'macro_available':int(row[list(mac)].notna().sum())}; s['forecasts'].append(rec); candidates.append(rec)
    corr=(-np.log(q)).diff().tail(63).corr(); chosen=list(s['positions']); reserve=max(0,min(s['cash'],.6*nav-sum(p['cost'] for p in s['positions'].values())))
    for p in sorted(candidates,key=lambda x:x['score'],reverse=True):
        c=p['currency']; amount=min(.2*nav,reserve)
        if len(chosen)>=3 or amount<100:break
        if p['score']<=0 or p['macro_available']<MIN_MACRO or c in chosen or any(abs(corr.loc[c,b])>.75 for b in chosen):continue
        s['pending'][c]=round(amount,2); reserve-=amount; chosen.append(c)
    s.update(date=day,nav=nav,latest=candidates,coefficients=beta); s['history'].append({'date':day,'value':nav}); return s

def fresh():return dict(cash=10000.,positions={},pending={},forecasts=[],history=[],log=[])
def main():
    OUT.mkdir(exist_ok=True); path=OUT/'acfm_state.json'; s=json.loads(path.read_text()) if path.exists() else fresh(); q=fetch(); m,status=macro(s); s=run(q,m,s); s['sources']=status; path.write_text(json.dumps(s,allow_nan=False,indent=2)); print(s['date'],s['nav'])
if __name__=='__main__':main()
