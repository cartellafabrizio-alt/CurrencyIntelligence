import unittest, numpy as np,pandas as pd
import engine as e
class Tests(unittest.TestCase):
 def test_accounting(self):
  s=e.fresh_state();s['pending']={'date':'2026-01-01','sell':[],'buy':{'USD':1000}}
  e.execute(s,{'USD':1.2},'2026-01-02');self.assertEqual(s['cash'],9000);self.assertAlmostEqual(e.value(s,{'USD':1.2}),9000+1000*(1-e.COST)**2)
  s['pending']={'date':'2026-01-02','sell':['USD'],'buy':{}};e.execute(s,{'USD':1.1},'2026-01-03');self.assertAlmostEqual(s['cash'],9000+1000*1.2/1.1*(1-e.COST)**2)
 def test_limit(self):
  s=e.fresh_state();s['pending']={'date':'2026-01-01','sell':[],'buy':{c:1000 for c in e.CURRENCIES[:5]}};e.execute(s,{c:1 for c in e.CURRENCIES},'2026-01-02');self.assertEqual(len(s['positions']),3)
 def test_features(self):
  rng=np.random.default_rng(42);q=pd.DataFrame(np.exp(rng.normal(0,.01,(400,3)).cumsum(0)),index=pd.bdate_range('2020-01-01',periods=400),columns=['USD','GBP','JPY']);a=e.features(q);d=q.index[300];self.assertAlmostEqual(a.loc[(d,'USD'),'y'],q.USD.iloc[301]/q.USD.iloc[322]-1);b=e.features(q.iloc[:301]);self.assertAlmostEqual(a.loc[(d,'USD'),'mom63'],b.loc[(d,'USD'),'mom63'])
 def test_gate(self):
  s=e.fresh_state();p=e.decide(s,pd.DataFrame(),None,{},'2026-01-01');self.assertFalse(p['buy']);self.assertEqual(p['actions'][0]['action'],'ATTENDI')
if __name__=='__main__':unittest.main()
