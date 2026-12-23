import unittest
from climbing_metrics import compute_frame, demo_points, MHR70, BODY25, Config

class KneeTests(unittest.TestCase):
    def test_layouts(self):
        for layout, mapping, n in [('mhr70',MHR70,70),('body25',BODY25,25)]:
            xy=[None]*n
            for k,i in mapping.items(): xy[i]=demo_points()[k]
            m=compute_frame(xy,layout=layout)['metrics']
            self.assertAlmostEqual(m['left_knee_deg']['value'],90)
            self.assertAlmostEqual(m['right_knee_deg']['value'],180)
    def test_missing_and_degenerate(self):
        p=demo_points(); del p['left_knee']
        m=compute_frame(p,layout='named')['metrics']
        self.assertIsNone(m['left_knee_deg']['value'])
        self.assertEqual(m['right_knee_deg']['value'],180)
        p=demo_points();p['left_knee']=p['left_hip']
        self.assertIsNone(compute_frame(p,layout='named')['metrics']['left_knee_deg']['value'])
    def test_confidence(self):
        p=demo_points();c={k:1 for k in p};c['left_ankle']=0.2
        m=compute_frame(p,layout='named',confidence=c,config=Config(min_confidence=.5))['metrics']
        self.assertIsNone(m['left_knee_deg']['value'])
        self.assertEqual(m['right_knee_deg']['value'],180)
