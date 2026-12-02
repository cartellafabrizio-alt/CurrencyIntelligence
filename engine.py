import csv, io, json, math, statistics as st, urllib.request, datetime as dt, pathlib, os
ROOT=pathlib.Path(__file__).parent; OUT=ROOT/'docs'; OUT.mkdir(exist_ok=True)
CURRENCIES=['USD','GBP','CHF','JPY','AUD','CAD','NZD','NOK','SEK','DKK','PLN','CZK','HUF','SGD','HKD','KRW','MXN','ZAR','INR','BRL','CNY']
# Conservative illustrative conversion cost, not a verified broker tariff.
COST=.005; BENCH=.02; HORIZONS=[21,63,126,252]
def fetch():
 url='https://data-api.ecb.europa.eu/service/data/EXR/D.'+'+'.join(CURRENCIES)+'.EUR.SP00.A?startPeriod=2006-01-01&format=csvdata'
 req=urllib.request.Request(url,headers={'Accept':'text/csv','User-Agent':'CurrencyResearch/1.0'})
 with urllib.request.urlopen(req,timeout=120) as r: raw=r.read().decode('utf-8-sig')
 data={c:{} for c in CURRENCIES}
 for row in csv.DictReader(io.StringIO(raw)):
  try:
   c=row['CURRENCY']; d=row['TIME_PERIOD']; v=float(row['OBS_VALUE']); dt.date.fromisoformat(d)
   if c in data and math.isfinite(v) and v>0: data[c][d]=v
  except (ValueError,KeyError): continue
 if not data['USD']: raise RuntimeError('No valid ECB data')
 return data

def signal(v,i):
 if i<252: return False
 # Foreign currency value in EUR: inverse of ECB quote. Trend and valuation filter.
 x=1/v[i]; hist=[1/z for z in v[i-252:i]]; mean=st.mean(hist)
 return x<mean*.98 and x>1/v[i-21] and x>1/v[i-63]

def ret(a,b): return a/b*(1-COST)**2-1

def evaluate(series):
 d=sorted(series); v=[series[k] for k in d]; rows=[]
 if len(v)<253:return []
 for h in HORIZONS:
  periods={}
  for name,lo,hi in [('development','2006','2017'),('validation','2017','2022'),('holdout','2022','9999')]:
   rr=[]; last=-1
   for i in range(252,len(v)-h-1):
    if i<=last or not (lo<=d[i][:4]<hi and d[i+h+1][:4]<hi) or not signal(v,i):continue
    # signal at close; enter next observation; no overlapping positions per currency/horizon
    j=i+1; k=j+h; days=(dt.date.fromisoformat(d[k])-dt.date.fromisoformat(d[j])).days
    r=ret(v[j],v[k]); b=(1+BENCH)**(days/365)-1; rr.append((r,b)); last=k
   n=len(rr); periods[name]={'n':n,'mean':st.mean(x[0] for x in rr) if n else None,'beat':sum(x>b for x,b in rr)/n if n else None,'worst':min(x[0] for x in rr) if n else None,'excess':st.mean(x-b for x,b in rr) if n else None}
  rows.append({'h':h,'periods':periods})
 return rows

def main():
 data=fetch(); latest=max(data['USD']); age=(dt.date.today()-dt.date.fromisoformat(latest)).days
 results=[]
 for c,s in data.items():
  if len(s)<253:continue
  dates=sorted(s); v=[s[d] for d in dates]; tests=evaluate(s); live=signal(v,len(v)-1) and dates[-1]==latest and age<=5
  results.append({'currency':c,'date':dates[-1],'rate':v[-1],'signal':live,'tests':tests,'history':[[d,s[d]] for d in dates[-400:]]})
 payload={'date':latest,'generated':dt.datetime.now(dt.timezone.utc).isoformat(),'stale':age>5,'cost':COST,'benchmark':BENCH,'results':results}
 tmp=OUT/'data.tmp'; tmp.write_text(json.dumps(payload,allow_nan=False)); tmp.replace(OUT/'data.json')
if __name__=='__main__':main()
