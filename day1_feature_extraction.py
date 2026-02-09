#!/usr/bin/env python3
"""
Day1: Source 聚类 - 从混乱照片集自动识别人物 (v1.4 架构 - 阶段0)

快速执行入口：
    python day1_feature_extraction.py

功能：
- 从 data/source/ 读取扁平混乱照片集
- 使用 DBSCAN 自动聚类识别人物
- 输出到 output/db/source_clusters.json（聚类结果）
- 输出到 output/db/source_identities.json（身份原型）
- 输出到 output/db/source_faces.jsonl（所有人脸记录）
"""

import sys
import subprocess
from pathlib import Path

def main():
    print("=" * 60)
    print("Day1: Source 聚类（从混乱照片集自动识别人物）")
    print("=" * 60)
    
    # 检查输入目录
    input_dir = Path("data/source")
    if not input_dir.exists():
        print(f"\n✗ 输入目录不存在: {input_dir}")
        print("\n创建示例目录结构...")
        input_dir.mkdir(parents=True, exist_ok=True)
        print(f"✓ 已创建: {input_dir}")
        print("\n请将待聚类图片放入该目录（扁平或嵌套结构均可），然后重新运行")
        sys.exit(1)
    
    # 统计图片数量
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = [
        f for f in input_dir.rglob('*')
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"\n✗ {input_dir} 目录为空，请添加待聚类图片")
        sys.exit(1)
    
    print(f"\n找到 {len(image_files)} 张待聚类图片")
    
    # 执行 source_clusterer
    cmd = [
        sys.executable,
        "src/source_clusterer.py",
        "--input-dir", "data/source",
        "--output-dir", "output/db",
        "--eps", "0.6",
        "--min-samples", "2"
    ]
    
    print("\n开始 DBSCAN 聚类...")
    print(f"命令: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        
        if result.returncode == 0:
            print("\n" + "=" * 60)
            print("✓ Day1 完成")
            print("=" * 60)
            print("\n输出文件:")
            print("  - output/db/source_faces.jsonl")
            print("  - output/db/source_clusters.json")
            print("  - output/db/source_identities.json")
            print("\n下一步: 运行 Day2 Target 视频人脸提取")
    
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 执行失败: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n用户中断")
        sys.exit(130)

if __name__ == "__main__":
    main()
