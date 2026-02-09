#!/usr/bin/env python3
"""测试 InsightFace 导入"""

try:
    import insightface
    print("✓ InsightFace 导入成功")
    print(f"  版本: {insightface.__version__}")
    
    import onnxruntime
    print(f"✓ ONNXRuntime 版本: {onnxruntime.__version__}")
    
    import cv2
    print(f"✓ OpenCV 版本: {cv2.__version__}")
    
    import numpy as np
    print(f"✓ NumPy 版本: {np.__version__}")
    
    print("\n所有依赖导入成功！")
    
except Exception as e:
    print(f"✗ 导入失败: {e}")
    import traceback
    traceback.print_exc()
