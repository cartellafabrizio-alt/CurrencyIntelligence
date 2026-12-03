"""Experimental FX research. No broker connection. Rates: foreign units per EUR."""
import io, json, zipfile, urllib.request, pathlib, datetime as dt, itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=pathlib.Path(__file__).parent; OUT=ROOT/'docs'
CURRENCIES='USD GBP CHF JPY AUD CAD NZD NOK SEK DKK PLN CZK HUF SGD HKD KRW MXN ZAR INR BRL CNY'.split()
COST=.005; BENCH=.02; H=21; VERSION='3.0-research'; INITIAL=10000.; MAX_WEIGHT=.20; MAX_TOTAL=.60

def fetch():
    url='https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip'
    with urllib.request.urlopen(url,timeout=90) as r: raw=r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        f=pd.read_csv(z.open('eurofxref-hist.csv'),index_col='Date',parse_dates=True)
    f=f.reindex(columns=CURRENCIES).apply(pd.to_numeric,errors='coerce').sort_index().loc['2006':]
    f=f.where(f>0).dropna(how='all'); return f

def features(q):
    x=-np.log(q); r=x.diff(); fs={f'mom{k}':x.diff(k) for k in (5,21,63,126,252)}
    fs.update({'z':(x-x.rolling(252).mean())/x.rolling(252).std(),'vol':r.rolling(21).std(),'vol63':r.rolling(63).std(),'market':r.mean(axis=1).rolling(21).sum().to_frame().reindex(columns=q.columns)})
    fs['market']=pd.DataFrame(np.repeat(r.mean(axis=1).rolling(21).sum().values[:,None],len(q.columns),axis=1),index=q.index,columns=q.columns)
    # Signal at t; simulated entry t+1, exit t+22. No same-reference fills.
    y=np.exp(x.shift(-H-1)-x.shift(-1))-1
    a=pd.concat({k:v.stack() for k,v in fs.items()},axis=1).replace([np.inf,-np.inf],np.nan).dropna(); a['y']=y.stack(); return a

def models():
    return {'ridge':make_pipeline(StandardScaler(),Ridge(alpha=100)), 'boost':HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=10,random_state=42)}

def forecasts(q):
    a=features(q); cols=[c for c in a if c!='y']; dates=q.index; records=[]; fitted={}; lastmonth=None
    # Monthly rolling training, 8 years maximum. Labels fully matured before prediction.
    for i in range(1000,len(dates)):
        d=dates[i]; month=(d.year,d.month)
        if month!=lastmonth:
            cutoff=dates[i-H-1]; start=d-pd.DateOffset(years=8)
            train=a.loc[(a.index.get_level_values(0)>=start)&(a.index.get_level_values(0)<=cutoff)].dropna()
            if len(train)<3000: continue
            fitted=models()
            for m in fitted.values(): m.fit(train[cols],train.y)
            lastmonth=month
        if d not in a.index.get_level_values(0):continue
        today=a.xs(d); p=pd.DataFrame({k:m.predict(today[cols]) for k,m in fitted.items()},index=today.index)
        p['momentum']=today.mom63/3; p['reversion']=-today.z*today.vol*np.sqrt(H)*.25
        p['ensemble']=p.mean(axis=1); p['actual']=today.y; p['vol']=today.vol*np.sqrt(H); p['date']=d; p['currency']=p.index; records.append(p.reset_index(drop=True))
    if not records: raise ValueError('Insufficient historical data')
    return pd.concat(records,ignore_index=True)

NAMES=['ridge','boost','momentum','reversion','ensemble']
def assess(pred,q):
    # Non-overlapping decision dates, portfolio-level excess; fixed thresholds, no tuning on test.
    ds=sorted(pred.date.unique()); rows=[]
    for d in ds[::H+1]:
        p=pred[pred.date==d].dropna(subset=['actual']);
        if p.empty:continue
        for name in NAMES:
            pick=p.assign(score=p[name]-2*COST-BENCH*H/252-.25*p.vol).query('score > 0').nlargest(3,'score')
            excess=sum(MAX_WEIGHT*((1+pick.actual)*(1-COST)**2-1-BENCH*H/252))
            rows.append({'date':pd.Timestamp(d),'model':name,'excess':float(excess),'active':bool(len(pick))})
    return pd.DataFrame(rows)

def stats(r):
    x=r.excess.to_numpy(); n=len(x); active=int(r.active.sum())
    if n<24:return {'n':n,'active':active,'mean':None,'lower':None}
    # Moving-block bootstrap of portfolio returns; conservative multiple-model gate.
    rng=np.random.default_rng(42); block=3; starts=rng.integers(0,n-block+1,(1500,int(np.ceil(n/block))))
    sample=x[(starts[:,:,None]+np.arange(block)).reshape(1500,-1)[:,:n]].mean(axis=1)
    return {'n':n,'active':active,'mean':float(x.mean()),'lower':float(np.quantile(sample,.01))}

def select(bt,date,q):
    # Only outcomes that have matured; fixed validation era and rolling recent evidence.
    i=q.index.get_loc(date); cutoff=q.index[max(0,i-H-1)]; past=bt[bt.date<=cutoff]
    report={}; eligible=[]
    for name in NAMES:
        r=past[past.model==name]; v=stats(r[(r.date>='2017')&(r.date<'2022')]); t=stats(r[r.date>='2022']); report[name]={'validation':v,'test':t}
        # 2022+ is a monitoring gate, not a pristine holdout. Future paper trading required.
        if all(s['lower'] is not None and s['lower']>0 and s['active']>=12 for s in (v,t)): eligible.append((v['lower'],name))
    return (max(eligible)[1] if eligible else None),report

def fresh_state():return {'cash':INITIAL,'positions':{},'pending':None,'history':[],'log':[],'decisions':[],'version':VERSION}
def value(s,r):return s['cash']+sum(p['qty']/float(r.get(c,p['last']))*(1-COST) for c,p in s['positions'].items())
def execute(s,r,date):
    plan=s['pending'];
    if not plan:return
    if plan['date']>=date:return
    # Never backfill trades at a historical price if the workflow missed a day.
    for c in plan['sell']:
        if c in s['positions'] and c in r:
            p=s['positions'].pop(c); proceeds=p['qty']/r[c]*(1-COST);s['cash']+=proceeds;s['log'].append({'date':date,'action':'VENDI','currency':c,'eur':proceeds,'pnl':proceeds-p['cost']})
    for c,amount in plan['buy'].items():
        if c in r and c not in s['positions'] and len(s['positions'])<3 and s['cash']>=amount:
            s['cash']-=amount;s['positions'][c]={'qty':amount*r[c]*(1-COST),'cost':amount,'last':r[c],'date':date};s['log'].append({'date':date,'action':'ACQUISTA','currency':c,'eur':amount})
    s['pending']=None

def decide(s,p,champ,r,date):
    nav=value(s,r); sell=[]; buy={}; actions=[]
    scores={} if not champ else {row.currency:float(getattr(row,champ)-2*COST-BENCH*H/252-.25*row.vol) for row in p.itertuples() if row.currency in r}
    # Fixed conservative policy; no leverage. No forced purchase. Hysteresis for switching.
    for c,pos in s['positions'].items():
        pnl=pos['qty']/r.get(c,pos['last'])*(1-COST)/pos['cost']-1
        exit_=c in r and (pnl<=-.08 or (champ is not None and c in scores and scores[c]<-.005))
        if exit_:sell.append(c)
        actions.append({'currency':c,'action':'VENDI' if exit_ else 'MANTIENI','reason':'Limite perdita o segnale deteriorato' if exit_ else 'Nessuna uscita qualificata'})
    # Switch only if the new forecast clears an additional round-trip hurdle.
    if champ and len(s['positions'])==3 and not sell:
        alternatives=[(v,c) for c,v in scores.items() if c not in s['positions']]
        current=[(scores[c],c) for c in s['positions'] if c in scores]
        if alternatives and current:
            best,new=max(alternatives); worst,old=min(current)
            if best>max(.005,worst+2*COST+.005):
                sell.append(old)
                for a in actions:
                    if a['currency']==old:a.update(action='SOSTITUISCI',reason='Alternativa con margine previsto superiore ai costi',replacement=new)
    held=set(s['positions'])-set(sell); cash=s['cash']+sum(s['positions'][c]['qty']/r[c]*(1-COST) for c in sell)
    exposure=sum(s['positions'][c]['qty']/r.get(c,s['positions'][c]['last'])*(1-COST) for c in held)
    for c,score in sorted(scores.items(),key=lambda z:-z[1]):
        if score<=.005 or c in s['positions'] or len(held)+len(buy)>=3:continue
        amount=round(min(MAX_WEIGHT*nav,cash,max(0,MAX_TOTAL*nav-exposure)),2)
        if amount<100:continue
        buy[c]=amount;cash-=amount;exposure+=amount;actions.append({'currency':c,'action':'ACQUISTA','eur':amount,'reason':'Segnale sperimentale positivo dopo costi e penalità rischio'})
    if not actions:actions=[{'action':'ATTENDI','reason':'Nessun modello o segnale qualificato'}]
    return {'date':date,'sell':sell,'buy':buy,'actions':actions,'model':champ}

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False));tmp.replace(path)
def run(q):
    OUT.mkdir(exist_ok=True); date=q.index[-1]; day=date.date().isoformat(); age=(dt.datetime.now(dt.timezone.utc).date()-date.date()).days
    if age<0 or age>5 or q.iloc[-1].count()<15:raise ValueError('Dati obsoleti o incompleti: nessuna operazione')
    pred=forecasts(q); bt=assess(pred,q); champ,report=select(bt,date,q); r={k:float(v) for k,v in q.iloc[-1].dropna().items()}; path=OUT/'pro_state.json';s=json.loads(path.read_text()) if path.exists() else fresh_state()
    if not s['history'] or s['history'][-1]['date']<day:
        if s['pending'] and s['pending']['date']!=q.index[-2].date().isoformat():s['pending']=None
        execute(s,r,day)
        for c,p in s['positions'].items():p['last']=r.get(c,p['last'])
        nav=value(s,r);s['history'].append({'date':day,'value':nav}); plan=decide(s,pred[pred.date==date],champ,r,day);s['pending']=plan;s['decisions'].append(plan);save(path,s)
    save(OUT/'pro_data.json',{'date':day,'rates':r,'cost':COST,'benchmark':BENCH,'model':champ,'report':report,'version':VERSION,'state':s,'generated':dt.datetime.now(dt.timezone.utc).isoformat()})
if __name__=='__main__':run(fetch())
