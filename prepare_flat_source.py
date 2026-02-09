#!/usr/bin/env python3
"""
数据准备脚本 - 将预分类数据转换为扁平混乱照片集

使用说明:
    python prepare_flat_source.py

功能:
- 将 data/source/person_*/*.jpg 打散到 data/source_flat/
- 生成扁平混乱照片集用于聚类测试
"""

import shutil
from pathlib import Path


def main():
    print("=" * 60)
    print("数据准备脚本：将预分类数据转换为扁平混乱照片集")
    print("=" * 60)
    
    source_dir = Path("data/source")
    flat_dir = Path("data/source_flat")
    
    # 检查源目录
    if not source_dir.exists():
        print(f"\n✗ 源目录不存在: {source_dir}")
        return
    
    # 查找所有 person_* 目录
    person_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('person_')])
    
    if not person_dirs:
        print(f"\n✗ 未找到 person_* 目录")
        return
    
    print(f"\n找到 {len(person_dirs)} 个身份目录")
    
    # 创建扁平目录
    flat_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ 创建扁平目录: {flat_dir}")
    
    # 统计图片
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    total_copied = 0
    
    for person_dir in person_dirs:
        images = [f for f in person_dir.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]
        print(f"\n{person_dir.name}: {len(images)} 张图片")
        
        for img in images:
            # 生成新文件名：person_X_原文件名.jpg
            new_name = f"{person_dir.name}_{img.name}"
            dest = flat_dir / new_name
            
            shutil.copy2(img, dest)
            total_copied += 1
    
    print(f"\n" + "=" * 60)
    print(f"✓ 完成！共复制 {total_copied} 张图片到 {flat_dir}")
    print("=" * 60)
    print("\n下一步:")
    print("  1. 备份原 data/source/:")
    print("     mv data/source data/source_backup")
    print("  2. 使用扁平目录:")
    print("     mv data/source_flat data/source")
    print("  3. 运行聚类:")
    print("     python day1_feature_extraction.py")


if __name__ == "__main__":
    main()
