import unittest
import pandas as pd
import research_v41 as v
class Tests(unittest.TestCase):
 def test_small(self):
  x=v.period_stats(pd.DataFrame({'excess':[.01]*20,'active':[True]*20})); self.assertAlmostEqual(x['mean'],.01); self.assertIsNone(x['lower']); self.assertEqual(x['status'],'insufficient_sample')
 def test_nan(self):
  with self.assertRaises(ValueError): v.period_stats(pd.DataFrame({'excess':[float('nan')],'active':[True]}))
 def test_cost(self): self.assertAlmostEqual(v.net('USD',1.2,1.2),1.1967/1.2033-1)
 def test_drawdown(self):
  x=v.metrics([{'nav':11000,'excess':.1,'active':True},{'nav':9900,'excess':-.1,'active':True}]); self.assertAlmostEqual(x['drawdown'],-.1)
 def test_cash(self):
  dates=pd.bdate_range('2022-01-01',periods=40); q=pd.DataFrame(1.2,index=dates,columns=v.UNIVERSE); f=pd.DataFrame(columns=['i','forecast']); x=v.simulate(q,f,5)['monitoring']; self.assertEqual(x['final_eur'],10000); self.assertEqual(x['trades'],0)
