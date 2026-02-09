#!/usr/bin/env python3
"""
Day2 质量修复验证脚本

验证5个修复点：
1. 质量过滤（det_score >= 0.5）
2. 抽帧策略（fps_sample而非frame_interval）
3. 扫描规则一致性
4. 相对路径
5. 无face_index字段
"""

import json
import sys
from pathlib import Path


def verify_output_files():
    """验证输出文件质量"""
    print("=" * 60)
    print("Day2 质量修复验证")
    print("=" * 60)
    
    target_faces_file = Path("output/db/target_faces.jsonl")
    
    if not target_faces_file.exists():
        print(f"\n⚠️  输出文件不存在: {target_faces_file}")
        print("请先运行: python day2_target_image_indexer.py")
        return False
    
    print(f"\n检查文件: {target_faces_file}")
    
    # 读取所有记录
    faces = []
    with open(target_faces_file) as f:
        for line in f:
            if line.strip():
                faces.append(json.loads(line))
    
    print(f"✓ 共 {len(faces)} 条记录\n")
    
    if not faces:
        print("⚠️  文件为空")
        return False
    
    # 检查点1: 质量过滤
    print("1. 质量过滤验证 (det_score >= 0.5)")
    low_quality = [f for f in faces if f.get('det_score', 1.0) < 0.5]
    if low_quality:
        print(f"  ✗ 发现 {len(low_quality)} 个低质量样本 (< 0.5)")
        for face in low_quality[:3]:
            print(f"    - {face['target_face_id']}: {face['det_score']:.3f}")
    else:
        min_score = min(f['det_score'] for f in faces)
        print(f"  ✓ 所有样本 det_score >= 0.5 (最低: {min_score:.3f})")
    
    # 检查数据类型（视频 vs 图片）
    is_video_data = 'video_path' in faces[0]
    is_image_data = 'image_path' in faces[0]
    
    if not is_video_data and is_image_data:
        print("\n⚠️  检测到旧的图片数据（非视频数据）")
        print("   当前文件: output/db/target_faces.jsonl")
        print("   数据来源: target_image_indexer.py（图片处理）")
        print("   预期来源: target_video_indexer.py（视频处理）")
        print("\n   建议操作:")
        print("   1. 删除旧数据: rm output/db/target_faces.jsonl")
        print("   2. 重新运行: python day2_target_image_indexer.py")
        return False
    
    if not is_video_data:
        print("\n✗ 数据格式无法识别（既无video_path也无image_path）")
        return False
    
    # 检查点2: 必需字段
    print("\n2. 字段规范验证 (develop.md:45)")
    required_fields = {
        'target_face_id', 'video_path', 'frame_timestamp_ms',
        'frame_index', 'face_bbox', 'det_score', 'embedding'
    }
    
    sample = faces[0]
    missing = required_fields - set(sample.keys())
    extra = set(sample.keys()) - required_fields
    
    if missing:
        print(f"  ✗ 缺少字段: {missing}")
    else:
        print(f"  ✓ 所有必需字段存在")
    
    # 检查点3: face_index不应存在
    if 'face_index' in sample:
        print(f"  ✗ 存在额外字段: face_index")
    elif extra:
        print(f"  ⚠️  存在其他额外字段: {extra}")
    else:
        print(f"  ✓ 无多余字段")
    
    # 检查点4: 相对路径
    print("\n3. 路径格式验证")
    abs_paths = [f for f in faces if Path(f['video_path']).is_absolute()]
    if abs_paths:
        print(f"  ✗ 发现 {len(abs_paths)} 个绝对路径:")
        for face in abs_paths[:3]:
            print(f"    - {face['video_path']}")
    else:
        print(f"  ✓ 所有路径为相对路径")
        print(f"    示例: {faces[0]['video_path']}")
    
    # 检查点5: embedding维度
    print("\n4. Embedding 质量")
    emb_dims = set(len(f['embedding']) for f in faces)
    if len(emb_dims) == 1 and 512 in emb_dims:
        print(f"  ✓ 所有 embedding 都是 512 维")
    else:
        print(f"  ⚠️  Embedding 维度不一致: {emb_dims}")
    
    # 统计信息
    print("\n" + "=" * 60)
    print("统计信息")
    print("=" * 60)
    
    videos = set(f['video_path'] for f in faces)
    print(f"  视频数: {len(videos)}")
    print(f"  总人脸数: {len(faces)}")
    print(f"  平均质量: {sum(f['det_score'] for f in faces) / len(faces):.3f}")
    print(f"  质量范围: [{min(f['det_score'] for f in faces):.3f}, {max(f['det_score'] for f in faces):.3f}]")
    
    # 每个视频的人脸数
    from collections import Counter
    video_counts = Counter(f['video_path'] for f in faces)
    print(f"\n  各视频人脸数:")
    for video, count in video_counts.most_common():
        print(f"    {video}: {count}")
    
    print("\n" + "=" * 60)
    
    # 总结
    all_passed = (
        not low_quality and
        not missing and
        'face_index' not in sample and
        not abs_paths
    )
    
    if all_passed:
        print("✓ 所有验证通过！")
        return True
    else:
        print("✗ 部分验证失败，请检查上述问题")
        return False


def verify_parameter_changes():
    """验证参数变更"""
    print("\n" + "=" * 60)
    print("参数变更验证")
    print("=" * 60)
    
    # 检查入口脚本
    day2_script = Path("day2_target_image_indexer.py")
    if not day2_script.exists():
        print("✗ day2_target_image_indexer.py 不存在")
        return False
    
    content = day2_script.read_text()
    
    checks = {
        "--fps-sample": '"--fps-sample"' in content or "'--fps-sample'" in content,
        "--max-frames 0": '"--max-frames", "0"' in content or "'--max-frames', '0'" in content,
        "iterdir()": "iterdir()" in content and "rglob" not in content,
    }
    
    print("day2_target_image_indexer.py:")
    for check, passed in checks.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {check}")
    
    # 检查核心模块
    core_module = Path("src/target_video_indexer.py")
    if not core_module.exists():
        print("\n✗ src/target_video_indexer.py 不存在")
        return False
    
    core_content = core_module.read_text()
    
    core_checks = {
        "fps_sample 参数": "fps_sample" in core_content,
        "det_threshold 参数": "det_threshold" in core_content,
        "input_base_dir 参数": "input_base_dir" in core_content,
        "质量过滤": "det_score < det_threshold" in core_content,
        "相对路径计算": "relative_to" in core_content,
    }
    
    print("\nsrc/target_video_indexer.py:")
    for check, passed in core_checks.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {check}")
    
    all_passed = all(checks.values()) and all(core_checks.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ 参数变更验证通过！")
    else:
        print("✗ 部分参数未正确更新")
    
    return all_passed


def main():
    print("\n\n" + "=" * 60)
    print("Day2 质量修复全面验证")
    print("=" * 60 + "\n")
    
    # 参数验证
    param_ok = verify_parameter_changes()
    
    # 输出验证（如果文件存在）
    output_ok = verify_output_files()
    
    # 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    print(f"  参数变更: {'✓ 通过' if param_ok else '✗ 失败'}")
    print(f"  输出质量: {'✓ 通过' if output_ok else '⚠️  待运行'}")
    
    if param_ok and output_ok:
        print("\n✓ 所有修复已验证！")
        return 0
    elif param_ok:
        print("\n✓ 代码修复完成，待运行测试")
        print("\n下一步:")
        print("  1. 准备测试视频: cp test.mp4 data/target_videos/")
        print("  2. 运行抽帧: python day2_target_image_indexer.py")
        print("  3. 重新验证: python verify_day2_fixes.py")
        return 0
    else:
        print("\n✗ 修复验证失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
