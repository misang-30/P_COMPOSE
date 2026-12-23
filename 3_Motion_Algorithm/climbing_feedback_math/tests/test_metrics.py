import unittest
from math import sqrt
from climbing_metrics import (compute_frame, analyze_sequence, bent_intervals,
                              Config, demo_points, MHR70, BODY25)

class TestMetrics(unittest.TestCase):
    def values(self,p=None,**kw):
        return compute_frame(p if p is not None else demo_points(),layout='named',**kw)['metrics']
    def test_known_geometry(self):
        m=self.values()
        self.assertAlmostEqual(m['left_elbow_deg']['value'],90)
        self.assertAlmostEqual(m['right_elbow_deg']['value'],180)
        self.assertAlmostEqual(m['left_shoulder_deg']['value'],0)
        self.assertAlmostEqual(m['left_arm_extension_pct']['value'],100/sqrt(2))
        self.assertAlmostEqual(m['right_arm_extension_pct']['value'],100)
        self.assertAlmostEqual(m['body_lean_abs_deg']['value'],0)
    def test_layouts(self):
        for layout,mapping,n in [('mhr70',MHR70,70),('body25',BODY25,25)]:
            p=[None]*n
            for name,i in mapping.items():p[i]=demo_points()[name]
            self.assertEqual(compute_frame(p,layout=layout)['metrics'],self.values())
    def test_normalized_aspect_ratio(self):
        p={k:[x/1920,y/1080] for k,(x,y) in demo_points().items()}
        m=self.values(p,coordinate_space='normalized',image_size=(1920,1080))
        for key,v in self.values().items():self.assertAlmostEqual(v['value'],m[key]['value'])
    def test_translation_scale(self):
        p={k:[x*2+55,y*2-10] for k,(x,y) in demo_points().items()}
        for key,v in self.values().items():self.assertAlmostEqual(v['value'],self.values(p)[key]['value'])
    def test_missing_not_zero(self):
        p=demo_points();p['left_wrist']=None;m=self.values(p)
        self.assertIsNone(m['left_elbow_deg']['value'])
        self.assertIsNone(m['arm_extension_mean_pct']['value'])
        self.assertEqual(m['right_elbow_deg']['value'],180)
        self.assertEqual(m['left_shoulder_deg']['value'],0)
    def test_degenerate(self):
        p=demo_points();p['left_elbow']=p['left_shoulder']
        self.assertIsNone(self.values(p)['left_elbow_deg']['value'])
    def test_confidence_unknown(self):
        self.assertIn('confidence_not_provided',self.values()['left_elbow_deg']['warnings'])
        self.assertIsNone(self.values(config=Config(require_confidence=True))['left_elbow_deg']['value'])
    def test_low_confidence(self):
        scores={k:.9 for k in demo_points()};scores['left_elbow']=.1
        m=self.values(confidence=scores,config=Config(min_confidence=.5))
        self.assertIsNone(m['left_elbow_deg']['value'])
        self.assertEqual(m['right_elbow_deg']['value'],180)
    def test_reject_xyz(self):
        p=demo_points();p['left_wrist']=[1,2,3]
        with self.assertRaises(ValueError):self.values(p)
    def test_nonfinite(self):
        p=demo_points();p['left_wrist']=[float('nan'),200]
        self.assertIsNone(self.values(p)['left_elbow_deg']['value'])
    def test_signed_and_y_up(self):
        p=demo_points();p['left_shoulder'][0]+=50;p['right_shoulder'][0]+=50
        down=self.values(p)
        self.assertGreater(down['body_lean_signed_deg']['value'],0)
        up=self.values({k:[x,-y] for k,(x,y) in p.items()},y_axis='up')
        self.assertEqual(down['body_lean_signed_deg']['value'],up['body_lean_signed_deg']['value'])
    def test_gap_events(self):
        frames=[{'time_s':t,'points':demo_points()} for t in (0,.1,.2,1.,1.1,1.2)]
        s=analyze_sequence(frames,layout='named')
        b=bent_intervals(s,side='left',threshold_deg=100,min_duration_s=.15,max_gap_s=.2)
        self.assertEqual(len(b['events']),2)
        self.assertAlmostEqual(b['bent_time_s'],.4)
        self.assertAlmostEqual(b['bent_ratio'],1)
    def test_no_valid_intervals(self):
        s=analyze_sequence([{'time_s':0,'points':{}}],layout='named')
        b=bent_intervals(s,side='left',threshold_deg=100,min_duration_s=.1,max_gap_s=.2)
        self.assertIsNone(b['bent_ratio'])
    def test_time_rejected(self):
        with self.assertRaises(ValueError):analyze_sequence([{'time_s':0,'points':{}},{'time_s':0,'points':{}}],layout='named')

if __name__=='__main__':unittest.main()
