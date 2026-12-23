# [11/17 추가] (최강 / Claude) 3D 경로 시험: python -m unittest -v test_3d_1117
import unittest
from math import acos, degrees, sqrt
from climbing_metrics import compute_frame, demo_points, MHR70


def demo3d():
    # 2D 데모 좌표에 z 를 붙이고, 왼팔 아래팔만 카메라 쪽(z)으로 굽힌다
    p = {k: [x, y, 0.0] for k, (x, y) in demo_points().items()}
    p['left_wrist'] = [100.0, 200.0, -100.0]     # 화면에서는 팔꿈치와 겹치고 3D 로는 90도
    p['right_wrist'] = [300.0, 300.0, 100.0]     # 화면에서는 곧은 팔, 3D 로는 135도
    return p


class Test3D(unittest.TestCase):
    def test_3d_used(self):
        m = compute_frame(demo_points(), layout='named', points3d=demo3d())['metrics']
        self.assertEqual(m['left_elbow_deg']['basis'], '3D')
        self.assertAlmostEqual(m['left_elbow_deg']['value'], 90)
        self.assertAlmostEqual(m['right_elbow_deg']['value'], 135)
        self.assertAlmostEqual(m['right_arm_extension_pct']['value'], 100 * sqrt(200**2 + 100**2) / (100 + sqrt(2) * 100))
        self.assertAlmostEqual(m['left_knee_deg']['value'], 90)
        self.assertEqual(m['body_lean_abs_deg']['basis'], '2D')
        r = compute_frame(demo_points(), layout='named', points3d=demo3d())   # [11/17 추가, 아스트라 검토]
        self.assertEqual(r['basis_counts'], {'3D': 8, '2D': 0})
        self.assertEqual(r['dimension'], '3D_joint_angles+2D_lean')
        self.assertEqual(m['arm_extension_mean_pct']['basis'], '3D')
        self.assertIsNotNone(m['arm_extension_mean_pct']['value'])
    def test_2d_unchanged_without_3d(self):
        m = compute_frame(demo_points(), layout='named')['metrics']
        self.assertEqual(m['right_elbow_deg']['value'], 180)
        self.assertEqual(m['right_elbow_deg']['basis'], '2D')
        self.assertNotIn('2d_projected_fallback', m['right_elbow_deg']['warnings'])
        # [11/17 수정, 아스트라 검토] 3D 입력이 없으면 'only' 경고, 몸통 기울기는 원래 2D 라 경고 없음
        self.assertIn('2d_projected_only', m['right_elbow_deg']['warnings'])
        self.assertNotIn('2d_projected_only', m['body_lean_abs_deg']['warnings'])
        r = compute_frame(demo_points(), layout='named')
        self.assertEqual(r['dimension'], '2D_projected')
        self.assertEqual(r['basis_counts'], {'3D': 0, '2D': 8})
    def test_fallback(self):
        p3 = demo3d(); del p3['right_wrist']
        m = compute_frame(demo_points(), layout='named', points3d=p3)['metrics']
        self.assertEqual(m['right_elbow_deg']['basis'], '2D')
        self.assertIn('2d_projected_fallback', m['right_elbow_deg']['warnings'])
        self.assertEqual(m['right_elbow_deg']['value'], 180)
        # [11/17 수정, 아스트라 검토] 왼팔 3D + 오른팔 2D -> 평균하지 않음
        self.assertIsNone(m['arm_extension_mean_pct']['value'])
        self.assertIn('mixed_basis', m['arm_extension_mean_pct']['reasons'])
        self.assertEqual(m['arm_extension_mean_pct']['basis'], 'mixed')
        r = compute_frame(demo_points(), layout='named', points3d=p3)
        self.assertEqual(r['basis_counts'], {'3D': 6, '2D': 2})
        self.assertEqual(r['dimension'], 'mixed_3D_2D+2D_lean')
    def test_mhr70_layout(self):
        xy = [None] * 70; xyz = [None] * 70
        for k, i in MHR70.items():
            xy[i] = demo_points()[k]; xyz[i] = demo3d()[k]
        a = compute_frame(xy, layout='mhr70', points3d=xyz)['metrics']
        b = compute_frame(demo_points(), layout='named', points3d=demo3d())['metrics']
        self.assertEqual(a, b)
    def test_bad_3d_shape(self):
        p3 = demo3d(); p3['left_wrist'] = [1, 2]
        with self.assertRaises(ValueError):
            compute_frame(demo_points(), layout='named', points3d=p3)


if __name__ == '__main__':
    unittest.main()
