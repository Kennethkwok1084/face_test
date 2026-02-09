#!/usr/bin/env python3
"""
综合验证脚本 - 验证 Day1 + Day2 修复
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def print_result(ok, message):
    prefix = "✅" if ok else "❌"
    print(f"  {prefix} {message}")


def run_test(name, fn):
    print(f"\n{name}")
    try:
        ok, msg = fn()
        print_result(ok, msg)
        return ok
    except Exception as exc:
        print_result(False, f"异常 - {exc}")
        return False


def test_primary_face():
    result = subprocess.run(
        [sys.executable, "test_primary_face.py"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode == 0 and "所有测试通过" in result.stdout:
        return True, "主体脸选择策略通过"
    return False, f"主体脸选择失败，退出码={result.returncode}"


def test_zero_norm_protection():
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    from source_indexer import cosine_similarity as source_cosine_similarity
    from target_image_indexer import cosine_similarity as target_cosine_similarity

    v1 = np.array([1.0, 2.0, 3.0])
    v2 = np.array([4.0, 5.0, 6.0])
    v0 = np.array([0.0, 0.0, 0.0])

    for func in (source_cosine_similarity, target_cosine_similarity):
        sim = func(v1, v2)
        sim_zero = func(v0, v1)
        if np.isnan(sim) or np.isinf(sim):
            return False, "正常向量返回了无效值"
        if sim_zero != 0.0:
            return False, f"零向量返回值错误: {sim_zero}"

    return True, "source/target 余弦相似度零范数保护正常"


def test_source_outputs():
    identity_file = Path("output/db/source_identities.json")
    faces_file = Path("output/db/source_faces.jsonl")

    if not identity_file.exists():
        return False, f"缺少关键文件: {identity_file}"
    if not faces_file.exists():
        return False, f"缺少关键文件: {faces_file}"

    with open(identity_file, "r", encoding="utf-8") as f:
        identities = json.load(f)

    if not isinstance(identities, dict):
        return False, "source_identities.json 结构应为字典"

    for person_name, identity in identities.items():
        if "prototype_embedding" not in identity or "num_valid_faces" not in identity:
            return False, f"{person_name} 缺少必需字段"
        emb = np.array(identity["prototype_embedding"])
        if len(emb) != 512:
            return False, f"{person_name} embedding 维度错误: {len(emb)}"
        if np.any(np.isnan(emb)) or np.any(np.isinf(emb)):
            return False, f"{person_name} prototype 包含 NaN/Inf"

    face_count = sum(1 for _ in open(faces_file, "r", encoding="utf-8"))
    return True, f"Source 输出有效（身份 {len(identities)}，人脸记录 {face_count}）"


def test_sorting_stability():
    targets = ["day1_feature_extraction.py", "src/source_indexer.py"]
    for file_path in targets:
        code = Path(file_path).read_text(encoding="utf-8")
        if "iterdir()" not in code or "sorted([" not in code:
            return False, f"{file_path} 未检测到 sorted + iterdir 组合"
    return True, "图片遍历排序策略存在"


def test_exception_isolation():
    targets = ["day1_feature_extraction.py", "src/source_indexer.py"]
    for file_path in targets:
        code = Path(file_path).read_text(encoding="utf-8")
        if "try:" not in code or "except Exception" not in code or "continue" not in code:
            return False, f"{file_path} 缺少 try/except/continue 隔离链"
    return True, "异常隔离机制存在"


def test_target_id_uniqueness():
    target_faces_file = Path("output/db/target_faces.jsonl")
    if not target_faces_file.exists():
        return False, f"缺少关键文件: {target_faces_file}"

    face_ids = []
    with open(target_faces_file, "r", encoding="utf-8") as f:
        for line in f:
            face = json.loads(line.strip())
            face_ids.append(face["target_face_id"])

    unique_count = len(set(face_ids))
    total_count = len(face_ids)
    if unique_count != total_count:
        return False, f"ID 不唯一: 总数={total_count}, 唯一={unique_count}"
    return True, f"Target ID 全唯一 ({unique_count}/{total_count})"


def test_target_format():
    target_faces_file = Path("output/db/target_faces.jsonl")
    if not target_faces_file.exists():
        return False, f"缺少关键文件: {target_faces_file}"

    required_fields = [
        "target_face_id",
        "image_path",
        "image_filename",
        "face_bbox",
        "det_score",
        "embedding",
    ]

    with open(target_faces_file, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    check_count = min(total_lines, max(10, int(total_lines * 0.2)))
    checked = 0

    with open(target_faces_file, "r", encoding="utf-8") as f:
        for line in f:
            checked += 1
            face = json.loads(line.strip())
            for field in required_fields:
                if field not in face:
                    return False, f"第{checked}行缺少字段: {field}"

            emb = np.array(face["embedding"])
            if len(emb) != 512:
                return False, f"第{checked}行 embedding 维度错误: {len(emb)}"
            if np.any(np.isnan(emb)) or np.any(np.isinf(emb)):
                return False, f"第{checked}行 embedding 包含 NaN/Inf"

            if checked >= check_count:
                break

    return True, f"Target 格式验证通过（检查 {checked}/{total_lines}）"


def test_output_format():
    code = Path("src/source_indexer.py").read_text(encoding="utf-8")
    if 'f"\\n="' in code or "f'\\n='" in code:
        return False, "检测到错误的 f-string 输出格式"
    return True, "输出格式检查通过"


def main():
    print("=" * 70)
    print("Bug 修复综合验证")
    print("=" * 70)

    tests = [
        ("[测试 1/8] 主体脸选择策略", test_primary_face),
        ("[测试 2/8] 余弦相似度零范数保护", test_zero_norm_protection),
        ("[测试 3/8] Source 身份库文件生成", test_source_outputs),
        ("[测试 4/8] 图片遍历顺序稳定性", test_sorting_stability),
        ("[测试 5/8] 异常隔离机制", test_exception_isolation),
        ("[测试 6/8] Target 人脸库ID唯一性", test_target_id_uniqueness),
        ("[测试 7/8] Target 人脸库格式验证", test_target_format),
        ("[测试 8/8] 输出格式正确性", test_output_format),
    ]

    results = [run_test(name, fn) for name, fn in tests]

    print("\n" + "=" * 70)
    if all(results):
        print("✅ 所有测试通过！")
        print("=" * 70)
        print("状态: 🟢 可安全进入 Day3")
        sys.exit(0)

    failed = [i + 1 for i, ok in enumerate(results) if not ok]
    print(f"❌ 部分测试失败，失败项: {failed}")
    print("=" * 70)
    sys.exit(1)


if __name__ == "__main__":
    main()
