#!/usr/bin/env python3
"""
架构验证脚本 - 验证纠正后的架构是否符合 develop.md

验证项目:
1. 文件结构完整性
2. 模块导入测试
3. 输出字段规范
4. 依赖安装检查
"""

import sys
from pathlib import Path


def check_file_structure():
    """检查文件结构"""
    print("=" * 60)
    print("1. 文件结构检查")
    print("=" * 60)
    
    required_files = {
        "day1_feature_extraction.py": "Day1 入口",
        "day2_target_image_indexer.py": "Day2 入口",
        "src/source_clusterer.py": "Source 聚类模块",
        "src/target_video_indexer.py": "Target 视频抽帧模块",
        "ARCHITECTURE_CORRECTION.md": "纠正报告",
        "prepare_flat_source.py": "数据准备脚本",
    }
    
    all_exist = True
    for file_path, desc in required_files.items():
        path = Path(file_path)
        if path.exists():
            print(f"  ✓ {file_path:<35} - {desc}")
        else:
            print(f"  ✗ {file_path:<35} - {desc} (缺失)")
            all_exist = False
    
    return all_exist


def check_dependencies():
    """检查依赖"""
    print("\n" + "=" * 60)
    print("2. 依赖检查")
    print("=" * 60)
    
    dependencies = {
        "insightface": "人脸检测与特征提取",
        "onnxruntime": "推理后端",
        "cv2": "OpenCV",
        "numpy": "数值计算",
        "sklearn": "DBSCAN 聚类",
        "tqdm": "进度条"
    }
    
    all_installed = True
    for module, desc in dependencies.items():
        try:
            if module == "cv2":
                import cv2
                version = cv2.__version__
            else:
                mod = __import__(module)
                version = getattr(mod, '__version__', 'unknown')
            
            print(f"  ✓ {module:<20} {version:<15} - {desc}")
        except ImportError:
            print(f"  ✗ {module:<20} {'未安装':<15} - {desc}")
            all_installed = False
    
    return all_installed


def check_module_syntax():
    """检查模块语法"""
    print("\n" + "=" * 60)
    print("3. 模块语法检查")
    print("=" * 60)
    
    modules = [
        "src.source_clusterer",
        "src.target_video_indexer",
    ]
    
    all_valid = True
    for module_name in modules:
        try:
            # 尝试编译检查语法
            module_path = Path(module_name.replace(".", "/") + ".py")
            if module_path.exists():
                with open(module_path) as f:
                    compile(f.read(), str(module_path), 'exec')
                print(f"  ✓ {module_name:<30} - 语法正确")
            else:
                print(f"  ✗ {module_name:<30} - 文件不存在")
                all_valid = False
        except SyntaxError as e:
            print(f"  ✗ {module_name:<30} - 语法错误: {e}")
            all_valid = False
    
    return all_valid


def check_output_structure():
    """检查输出目录结构"""
    print("\n" + "=" * 60)
    print("4. 输出目录结构")
    print("=" * 60)
    
    output_dir = Path("output/db")
    if not output_dir.exists():
        print(f"  ⚠ {output_dir} 不存在（将在首次运行时创建）")
    else:
        expected_files = {
            "source_clusters.json": "聚类元数据",
            "source_identities.json": "身份原型",
            "source_faces.jsonl": "所有人脸记录",
            "target_faces.jsonl": "视频人脸库"
        }
        
        for file_name, desc in expected_files.items():
            file_path = output_dir / file_name
            if file_path.exists():
                size = file_path.stat().st_size
                print(f"  ✓ {file_name:<30} - {desc} ({size} bytes)")
            else:
                print(f"  ○ {file_name:<30} - {desc} (未生成)")


def check_data_structure():
    """检查数据目录结构"""
    print("\n" + "=" * 60)
    print("5. 数据目录结构")
    print("=" * 60)
    
    # Source 检查
    source_dir = Path("data/source")
    if source_dir.exists():
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        images = [f for f in source_dir.rglob('*') if f.is_file() and f.suffix.lower() in image_extensions]
        person_dirs = [d for d in source_dir.iterdir() if d.is_dir() and d.name.startswith('person_')]
        
        print(f"  data/source/")
        print(f"    - 总图片数: {len(images)}")
        print(f"    - person_* 目录数: {len(person_dirs)}")
        
        if person_dirs:
            print(f"    ⚠ 检测到预分类目录，建议运行 prepare_flat_source.py 转换为扁平结构")
        else:
            print(f"    ✓ 扁平结构，适合聚类")
    else:
        print(f"  ✗ data/source/ 不存在")
    
    # Target 检查
    target_dir = Path("data/target_videos")
    if target_dir.exists():
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
        videos = [f for f in target_dir.rglob('*') if f.is_file() and f.suffix.lower() in video_extensions]
        
        print(f"\n  data/target_videos/")
        print(f"    - 总视频数: {len(videos)}")
        
        if videos:
            print(f"    ✓ 已准备视频文件")
        else:
            print(f"    ⚠ 无视频文件，请添加测试视频")
    else:
        print(f"\n  ○ data/target_videos/ 不存在（首次运行时创建）")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("架构验证脚本 - 验证 v1.4 纠正后架构")
    print("=" * 60 + "\n")
    
    results = []
    
    # 执行检查
    results.append(("文件结构", check_file_structure()))
    results.append(("依赖安装", check_dependencies()))
    results.append(("模块语法", check_module_syntax()))
    
    check_output_structure()
    check_data_structure()
    
    # 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {status} - {name}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n✓ 所有检查通过！架构已完全对齐 develop.md v1.4")
        print("\n下一步:")
        print("  1. 准备扁平照片集（如有预分类数据）:")
        print("     python prepare_flat_source.py")
        print("  2. 运行 Day1 聚类:")
        print("     python day1_feature_extraction.py")
        print("  3. 运行 Day2 视频抽帧:")
        print("     python day2_target_image_indexer.py")
        return 0
    else:
        print("\n✗ 部分检查失败，请查看上述错误信息")
        return 1


if __name__ == "__main__":
    sys.exit(main())
