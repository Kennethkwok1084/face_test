#!/usr/bin/env python3
"""
Day2: Target 视频人脸库构建（视频抽帧提取）

快速执行入口：
    python day2_target_image_indexer.py

功能：
- 从 data/target_videos/ 读取视频文件
- 抽帧提取主体人脸 embedding
- 输出到 output/db/target_faces.jsonl（用于 Day3 匹配分类）
"""

import sys
import subprocess
from pathlib import Path

def main():
    print("=" * 60)
    print("Day2: Target 视频人脸库构建（视频抽帧）")
    print("=" * 60)
    
    # 检查输入目录
    input_dir = Path("data/target_videos")
    if not input_dir.exists():
        print(f"\n✗ 输入目录不存在: {input_dir}")
        print("\n创建示例目录结构...")
        input_dir.mkdir(parents=True, exist_ok=True)
        print(f"✓ 已创建: {input_dir}")
        print("\n请将目标视频放入该目录，然后重新运行")
        sys.exit(1)
    
    # 统计视频数量（一级目录扫描，与核心模块保持一致）
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    video_files = [
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    ]
    
    if not video_files:
        print(f"\n✗ {input_dir} 目录为空，请添加视频文件")
        sys.exit(1)
    
    print(f"\n找到 {len(video_files)} 个视频文件")
    
    # 执行 target_video_indexer
    cmd = [
        sys.executable,
        "src/target_video_indexer.py",
        "--input-dir", "data/target_videos",
        "--output-dir", "output/db",
        "--fps-sample", "1.0",  # 每秒采样1帧
        "--max-frames", "0"     # 0表示不限制
    ]
    
    print("\n开始视频抽帧与人脸提取...")
    print(f"命令: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        
        if result.returncode == 0:
            print("\n" + "=" * 60)
            print("✓ Day2 完成")
            print("=" * 60)
            print("\n输出文件:")
            print("  - output/db/target_faces.jsonl")
            print("\n下一步: 运行 Day3 匹配分类")
    
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 执行失败: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n用户中断")
        sys.exit(130)

if __name__ == "__main__":
    main()
