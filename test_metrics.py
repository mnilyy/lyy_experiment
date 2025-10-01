# test_metrics.py
import unittest
import numpy as np
import math
import sys

# 导入你写好的 metrics 模块（按你保存的位置调整导入路径）
# 假设你把实现放在 metrics/metrics.py 并且项目已在 PYTHONPATH 或使用 -m 运行
from metrics.metrics import dice_binary, iou_binary, dice_batch, iou_batch, evaluate_batch

# 尝试导入 HD/ASSD 相关函数；如果没有安装 scipy，测试会跳过相应断言
try:
    from metrics.metrics import hausdorff95, assd
    SCIPY_OK = True
except Exception as e:
    hausdorff95 = None
    assd = None
    SCIPY_OK = False

def make_empty(h=32, w=32):
    return np.zeros((h,w), dtype=np.uint8)

def make_filled_rect(h=32, w=32, y0=8, x0=8, hh=10, ww=10):
    m = np.zeros((h,w), dtype=np.uint8)
    m[y0:y0+hh, x0:x0+ww] = 1
    return m

class TestMetrics(unittest.TestCase):

    def test_identical_full_mask(self):
        a = make_filled_rect(h=32,w=32,y0=5,x0=5,hh=10,ww=10)
        b = a.copy()
        self.assertAlmostEqual(dice_binary(a,b), 1.0, places=7, msg="Dice of identical masks should be 1")
        self.assertAlmostEqual(iou_binary(a,b), 1.0, places=7, msg="IoU of identical masks should be 1")
        if SCIPY_OK:
            self.assertEqual(hausdorff95(a,b), 0.0)
            self.assertEqual(assd(a,b), 0.0)
        else:
            print("[SKIP] HD95/ASSD tests skipped: scipy not available")

    def test_both_empty(self):
        a = make_empty(32,32)
        b = make_empty(32,32)
        self.assertAlmostEqual(dice_binary(a,b), 1.0)
        self.assertAlmostEqual(iou_binary(a,b), 1.0)
        if SCIPY_OK:
            self.assertEqual(hausdorff95(a,b), 0.0)
            self.assertEqual(assd(a,b), 0.0)
        else:
            print("[SKIP] HD95/ASSD tests skipped: scipy not available")

    def test_one_empty_one_nonempty(self):
        a = make_empty(32,32)
        b = make_filled_rect(32,32,5,5,10,10)
        self.assertAlmostEqual(dice_binary(a,b), 0.0)
        self.assertAlmostEqual(iou_binary(a,b), 0.0)
        if SCIPY_OK:
            # HD95 / ASSD should be inf if one mask is empty and the other non-empty by our implementation
            h = hausdorff95(a,b)
            self.assertTrue(math.isinf(h))
            self.assertTrue(math.isinf(assd(a,b)))
        else:
            print("[SKIP] HD95/ASSD tests skipped: scipy not available")

    def test_partial_overlap_expected_values(self):
        # construct two rectangles with known intersection
        A = make_filled_rect(32,32, y0=8, x0=8, hh=10, ww=10)   # covers rows 8..17, cols 8..17 => area 100
        B = make_filled_rect(32,32, y0=12, x0=12, hh=10, ww=10) # shifted by 4 down-right; overlap area = (8..17) ∩ (12..21) => rows 12..17 (6 rows) & cols 12..17 (6 cols) => area 36
        inter = 36
        areaA = 100
        areaB = 100
        expected_dice = (2.0 * inter) / (areaA + areaB)  # 72 / 200 = 0.36
        expected_iou = inter / (areaA + areaB - inter)   # 36 / (200 - 36) = 36/164 = ~0.219512
        d = dice_binary(A,B)
        i = iou_binary(A,B)
        self.assertAlmostEqual(d, expected_dice, places=6, msg=f"dice mismatch {d} vs {expected_dice}")
        self.assertAlmostEqual(i, expected_iou, places=6, msg=f"iou mismatch {i} vs {expected_iou}")

    def test_single_pixel_distance_hd95_assd(self):
        # place single pixel at (10,10) and (10,13) -> Euclidean distance = 3.0
        a = np.zeros((64,64), dtype=np.uint8)
        b = np.zeros((64,64), dtype=np.uint8)
        a[10,10] = 1
        b[10,13] = 1
        d = math.dist((10,10), (10,13))
        self.assertAlmostEqual(d, 3.0)
        if SCIPY_OK:
            hd = hausdorff95(a,b)
            asd = assd(a,b)
            # For single point masks, hd95 and assd should equal the distance
            self.assertAlmostEqual(hd, d, places=6)
            self.assertAlmostEqual(asd, d, places=6)
        else:
            print("[SKIP] HD95/ASSD tests skipped: scipy not available")

    def test_batch_helpers(self):
        A1 = make_filled_rect(32,32,4,4,8,8)
        A2 = make_filled_rect(32,32,16,16,6,6)
        B1 = A1.copy()
        B2 = make_empty(32,32)
        preds = np.stack([A1, A2], axis=0)
        gts = np.stack([B1, B2], axis=0)
        dice_vals = dice_batch(preds, gts)
        iou_vals = iou_batch(preds, gts)
        # first sample identical -> dice 1, second sample predicted region non-empty vs empty -> dice 0
        self.assertAlmostEqual(dice_vals[0], 1.0)
        self.assertAlmostEqual(dice_vals[1], 0.0)
        self.assertAlmostEqual(iou_vals[0], 1.0)
        self.assertAlmostEqual(iou_vals[1], 0.0)

    def test_evaluate_batch_summary(self):
        # small end-to-end for evaluate_batch
        A = make_filled_rect(32,32,8,8,5,5)
        B = A.copy()
        preds = np.stack([A], axis=0)
        gts = np.stack([B], axis=0)
        res = evaluate_batch(preds, gts, metrics=('dice','iou'))
        self.assertIn('dice', res)
        self.assertIn('dice_summary', res)
        self.assertAlmostEqual(res['dice'][0], 1.0)
        self.assertAlmostEqual(res['iou'][0], 1.0)


if __name__ == '__main__':
    print("Running test_metrics.py")
    if not SCIPY_OK:
        print("[INFO] scipy not available; HD95/ASSD tests will be skipped.")
    unittest.main(verbosity=2)
