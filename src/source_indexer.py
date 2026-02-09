#!/usr/bin/env python3
"""
Source 身份库构建模块 (v1.3 架构)
功能：
1. 为每个身份建立稳定的原型向量（prototype）
2. 主体脸选择（det_score * face_area）
3. Embedding L2 归一化与均值计算
4. 离群样本剔除（可选）
"""

import sys
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
from tqdm import tqdm

def select_primary_face(faces, img_shape):
    """
    选择主体脸：det_score * face_area 最大者
    
    Args:
        faces: InsightFace 检测到的人脸列表
        img_shape: 图片尺寸 (height, width, channels)
    
    Returns:
        主体脸对象 或 None
    """
    if not faces:
        return None
    
    if len(faces) == 1:
        return faces[0]
    
    # 计算每个人脸的得分
    scores = []
    for face in faces:
        bbox = face.bbox  # [x1, y1, x2, y2]
        face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        det_score = face.det_score
        score = det_score * face_area
        scores.append(score)
    
    # 返回得分最高的人脸
    primary_idx = np.argmax(scores)
    return faces[primary_idx]

def normalize_embedding(embedding):
    """L2 归一化"""
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm

def cosine_similarity(vec1, vec2):
    """计算余弦相似度（带零范数保护）"""
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    # 零范数保护（Medium Priority Fix）
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def build_source_identity(person_name, source_dir, app, outlier_threshold=0.25):
    """
    为单个身份构建原型向量
    
    Args:
        person_name: 身份名称
        source_dir: 图片目录 Path
        app: InsightFace app 实例
        outlier_threshold: 离群样本阈值（与 prototype 相似度低于此值则剔除）
    
    Returns:
        identity_data: dict 包含 prototype_embedding 等信息
        faces_details: list 每个人脸的详细信息（用于source_faces.jsonl）
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = sorted([  # 排序保证可复现性（Medium Priority Fix）
        f for f in source_dir.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ])
    
    if not image_files:
        print(f"警告: {person_name} 目录下无图片")
        return None, []
    
    print(f"\n处理身份: {person_name} ({len(image_files)} 张图片)")
    
    # 第一轮：提取所有有效 embedding
    embeddings = []
    valid_images = []
    faces_details = []  # 保存详细信息
    
    for img_file in tqdm(image_files, desc=f"  提取 {person_name}"):
        try:  # 异常隔离（Medium Priority Fix）
            img = cv2.imread(str(img_file))
            if img is None:
                print(f"  警告: 无法读取 {img_file.name}")
                continue
            
            faces = app.get(img)
            if len(faces) == 0:
                print(f"  警告: {img_file.name} 未检测到人脸")
                continue
            
            # 选择主体脸
            face = select_primary_face(faces, img.shape)
            embedding = normalize_embedding(face.embedding)
            
            embeddings.append(embedding)
            valid_images.append(str(img_file))
            
            # 保存详细信息（用于source_faces.jsonl，增强字段）
            faces_details.append({
                "source_name": person_name,
                "image_path": str(img_file),
                "embedding": embedding.tolist(),
                "bbox": face.bbox.tolist(),
                "det_score": float(face.det_score)
            })
        except Exception as e:
            print(f"  错误: {img_file.name} 处理失败 - {e}")
            continue
    
    if len(embeddings) == 0:
        print(f"错误: {person_name} 无有效人脸")
        return None, []
    
    # 计算初步 prototype
    embeddings_array = np.array(embeddings)
    prototype = embeddings_array.mean(axis=0)
    prototype = normalize_embedding(prototype)
    
    # 可选：离群剔除
    if outlier_threshold > 0 and len(embeddings) > 2:
        similarities = [cosine_similarity(emb, prototype) for emb in embeddings]
        valid_indices = [i for i, sim in enumerate(similarities) if sim >= outlier_threshold]
        
        # 防止剔除后样本为空（High Priority Fix）
        if len(valid_indices) == 0:
            print(f"  ⚠️  警告: 所有样本都被判定为离群，保留原始样本")
        elif len(valid_indices) < len(embeddings):
            print(f"  剔除 {len(embeddings) - len(valid_indices)} 个离群样本")
            embeddings = [embeddings[i] for i in valid_indices]
            valid_images = [valid_images[i] for i in valid_indices]
            faces_details = [faces_details[i] for i in valid_indices]  # 同步过滤
            
            # 重新计算 prototype
            embeddings_array = np.array(embeddings)
            prototype = embeddings_array.mean(axis=0)
            prototype = normalize_embedding(prototype)
    
    identity_data = {
        "num_images": len(image_files),
        "num_valid_faces": len(embeddings),
        "prototype_embedding": prototype.tolist(),
        "reference_images": valid_images
    }
    
    print(f"  ✓ 有效样本: {len(embeddings)}/{len(image_files)}")
    
    return identity_data, faces_details

def main():
    """主函数：构建 Source 身份库（Medium Priority Fix）"""
    print("=" * 60)
    print("Source 身份库构建")
    print("=" * 60)
    
    # 加载 InsightFace
    try:
        import insightface
        print("\n加载 InsightFace 模型...")
        app = insightface.app.FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider']
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        sys.exit(1)
    
    # 扫描 Source 目录
    source_root = Path("data/source")
    if not source_root.exists():
        print(f"\n✗ Source 目录不存在: {source_root}")
        sys.exit(1)
    
    person_dirs = sorted([d for d in source_root.iterdir() if d.is_dir() and d.name.startswith('person_')])  # 只扫描person_*目录
    if not person_dirs:
        print(f"\n✗ 未找到任何身份目录")
        sys.exit(1)
    
    print(f"\n找到 {len(person_dirs)} 个身份")
    
    # 构建身份库
    identities = {}
    all_faces = []  # 用于 source_faces.jsonl（增强字段）
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        identity_data, faces_details = build_source_identity(person_name, person_dir, app)
        if identity_data:
            identities[person_name] = identity_data
            all_faces.extend(faces_details)  # 收集详细信息
    
    # 保存身份原型
    output_dir = Path("output/db")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    identities_file = output_dir / "source_identities.json"
    with open(identities_file, 'w', encoding='utf-8') as f:
        json.dump(identities, f, indent=2, ensure_ascii=False)
    
    # 保存单个人脸记录（develop.md 约定）
    faces_file = output_dir / "source_faces.jsonl"
    with open(faces_file, 'w', encoding='utf-8') as f:
        for face in all_faces:
            f.write(json.dumps(face, ensure_ascii=False) + '\n')
    
    print("\n" + "=" * 60)
    print(f"✓ 身份库已保存: {identities_file}")
    print(f"✓ 人脸记录已保存: {faces_file}")
    print(f"  总身份数: {len(identities)}")
    print(f"  总人脸数: {len(all_faces)}")
    print("=" * 60)

if __name__ == "__main__":
    main()
