#!/usr/bin/env python3
"""
验证 Day1 改进：测试主体脸选择策略
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# 导入 day1 代码中的函数
sys.path.insert(0, str(Path(__file__).parent))

def test_primary_face_selection():
    """测试主体脸选择逻辑"""
    print("=" * 60)
    print("Day1 改进验证：主体脸选择策略")
    print("=" * 60)
    
    # 模拟多人脸场景
    class MockFace:
        def __init__(self, bbox, det_score):
            self.bbox = bbox  # [x1, y1, x2, y2]
            self.det_score = det_score
    
    # 场景1：两个人脸，面积相同但检测分数不同
    print("\n场景1: 面积相同，检测分数不同")
    faces1 = [
        MockFace([100, 100, 200, 200], 0.95),  # 面积=10000, 分数=0.95
        MockFace([300, 100, 400, 200], 0.85),  # 面积=10000, 分数=0.85
    ]
    
    from day1_feature_extraction import select_primary_face
    
    primary = select_primary_face(faces1, (480, 640, 3))
    print(f"  人脸1: bbox={faces1[0].bbox}, det_score={faces1[0].det_score}, score={0.95*10000}")
    print(f"  人脸2: bbox={faces1[1].bbox}, det_score={faces1[1].det_score}, score={0.85*10000}")
    selected_idx = faces1.index(primary) + 1
    print(f"  ✓ 选择: 人脸{selected_idx} (预期: 人脸1)")
    assert selected_idx == 1, f"场景1失败: 应选人脸1，实际选了人脸{selected_idx}"
    
    # 场景2：两个人脸，检测分数相同但面积不同
    print("\n场景2: 检测分数相同，面积不同")
    faces2 = [
        MockFace([100, 100, 200, 200], 0.90),  # 面积=10000
        MockFace([300, 100, 450, 250], 0.90),  # 面积=22500
    ]
    
    primary = select_primary_face(faces2, (480, 640, 3))
    area1 = 10000
    area2 = 22500
    print(f"  人脸1: 面积={area1}, det_score={faces2[0].det_score}, score={0.90*area1}")
    print(f"  人脸2: 面积={area2}, det_score={faces2[1].det_score}, score={0.90*area2}")
    selected_idx = faces2.index(primary) + 1
    print(f"  ✓ 选择: 人脸{selected_idx} (预期: 人脸2, 面积更大)")
    assert selected_idx == 2, f"场景2失败: 应选人脸2，实际选了人脸{selected_idx}"
    
    # 场景3：综合因素
    print("\n场景3: 综合考虑面积和检测分数")
    faces3 = [
        MockFace([100, 100, 300, 300], 0.75),  # 面积=40000, score=30000
        MockFace([350, 150, 450, 250], 0.98),  # 面积=10000, score=9800
    ]
    
    primary = select_primary_face(faces3, (480, 640, 3))
    area1 = 40000
    area2 = 10000
    print(f"  人脸1: 面积={area1}, det_score={faces3[0].det_score}, score={0.75*area1}")
    print(f"  人脸2: 面积={area2}, det_score={faces3[1].det_score}, score={0.98*area2}")
    selected_idx = faces3.index(primary) + 1
    print(f"  ✓ 选择: 人脸{selected_idx} (预期: 人脸1, 综合得分更高)")
    assert selected_idx == 1, f"场景3失败: 应选人脸1，实际选了人脸{selected_idx}"
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过 - 主体脸选择策略正确")
    print("=" * 60)

if __name__ == "__main__":
    test_primary_face_selection()
