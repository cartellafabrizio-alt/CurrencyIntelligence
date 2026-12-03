import unittest
import research_v4 as v
class Tests(unittest.TestCase):
 def test_usd(self): self.assertAlmostEqual(v.net('USD',1.2,1.2),1.1967/1.2033-1)
 def test_aud(self): self.assertAlmostEqual(v.net('AUD',1.6,1.6),.9965/1.0035-1)
 def test_stress(self): self.assertLess(v.net('CAD',1.5,1.5,2),v.net('CAD',1.5,1.5))
 def test_gain(self): self.assertGreater(v.net('USD',1.2,1.1),0)
 def test_universe(self): self.assertNotIn('BRL',v.UNIVERSE); self.assertNotIn('CHF',v.UNIVERSE)
