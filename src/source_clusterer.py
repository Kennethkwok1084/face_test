#!/usr/bin/env python3
"""
Source 聚类模块 (v1.4 架构 - 阶段0)
功能：
1. 从扁平混乱照片集自动聚类识别人物
2. 使用 DBSCAN 无监督聚类
3. 输出 source_clusters.json（聚类元数据）
4. 输出 source_faces.jsonl（所有人脸记录）
5. 输出 source_identities.json（每个人物的原型）
"""

import sys
import json
import argparse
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
    
    scores = []
    for face in faces:
        bbox = face.bbox
        face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        det_score = face.det_score
        score = det_score * face_area
        scores.append(score)
    
    primary_idx = np.argmax(scores)
    return faces[primary_idx]

def normalize_embedding(embedding):
    """L2 归一化"""
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm

def cosine_similarity(vec1, vec2):
    """计算余弦相似度"""
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def extract_all_faces(source_dir, app):
    """
    从扁平目录提取所有人脸
    
    Args:
        source_dir: 源图片目录 Path
        app: InsightFace app 实例
    
    Returns:
        tuple[list, int]: (人脸记录列表, 输入图片总数)
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = sorted([
        f for f in source_dir.rglob('*')
        if f.is_file() and f.suffix.lower() in image_extensions
    ])
    
    if not image_files:
        print(f"\n✗ {source_dir} 目录下无图片")
        return [], 0
    
    print(f"\n找到 {len(image_files)} 张图片")
    faces_data = []
    face_id_counter = 0
    
    for img_file in tqdm(image_files, desc="提取人脸"):
        try:
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            
            faces = app.get(img)
            
            if len(faces) > 0:
                primary_face = select_primary_face(faces, img.shape)
                
                if primary_face is not None:
                    embedding = normalize_embedding(primary_face.embedding)
                    
                    # develop.md 示例使用 data/source/... 路径，优先产出仓库相对路径
                    try:
                        image_path = str(img_file.relative_to(Path(".")))
                    except ValueError:
                        image_path = str(img_file.relative_to(source_dir.parent))

                    face_info = {
                        "face_id": f"sf_{face_id_counter:06d}",
                        "image_path": image_path,
                        "image_filename": img_file.name,
                        "face_bbox": primary_face.bbox.tolist(),
                        "det_score": float(primary_face.det_score),
                        "embedding": embedding.tolist()
                    }
                    
                    faces_data.append(face_info)
                    face_id_counter += 1
        
        except Exception as e:
            print(f"\n警告: {img_file.name} 处理失败 - {e}")
    
    return faces_data, len(image_files)

def dbscan_clustering(faces_data, eps=0.6, min_samples=2):
    """
    使用 DBSCAN 进行人脸聚类
    
    Args:
        faces_data: 所有人脸数据列表
        eps: DBSCAN eps 参数（距离阈值）
        min_samples: DBSCAN min_samples 参数（最小样本数）
    
    Returns:
        clusters: 聚类结果字典
        labels: 每个样本的聚类标签
    """
    if len(faces_data) == 0:
        return {}, []
    
    # 提取 embeddings
    embeddings = np.array([np.array(face['embedding']) for face in faces_data])
    
    # 计算距离矩阵（1 - cosine_similarity）
    from sklearn.cluster import DBSCAN
    
    # DBSCAN 使用预计算距离矩阵
    n = len(embeddings)
    distance_matrix = np.zeros((n, n))
    
    print("\n计算相似度矩阵...")
    for i in tqdm(range(n)):
        for j in range(i + 1, n):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            dist = 1 - sim  # 转换为距离
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
    
    print(f"\n运行 DBSCAN (eps={eps}, min_samples={min_samples})...")
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
    labels = clustering.fit_predict(distance_matrix)
    
    # 组织聚类结果
    clusters = {}
    noise_indices = []
    
    for label in set(labels):
        if label == -1:  # 噪声点
            noise_indices = [i for i, l in enumerate(labels) if l == -1]
        else:
            cluster_indices = [i for i, l in enumerate(labels) if l == label]
            clusters[label] = cluster_indices
    
    return clusters, labels, noise_indices

def build_identities_from_clusters(faces_data, clusters, labels):
    """
    从聚类结果构建身份原型
    
    Args:
        faces_data: 所有人脸数据
        clusters: 聚类字典
        labels: 聚类标签
    
    Returns:
        identities: 身份字典
    """
    identities = {}
    
    for cluster_id, indices in clusters.items():
        # 计算原型向量（均值）
        embeddings = np.array([np.array(faces_data[i]['embedding']) for i in indices])
        prototype = embeddings.mean(axis=0)
        prototype = normalize_embedding(prototype)
        
        # 找到最接近原型的图片作为代表图
        similarities = [cosine_similarity(prototype, embeddings[i]) for i in range(len(indices))]
        representative_idx = indices[np.argmax(similarities)]
        
        person_name = f"person_{cluster_id + 1}"
        
        identities[person_name] = {
            "cluster_id": int(cluster_id),
            "num_images": len(indices),
            "num_valid_faces": len(indices),
            "prototype_embedding": prototype.tolist(),
            "representative_image": faces_data[representative_idx]['image_path'],
            "member_face_ids": [faces_data[i]['face_id'] for i in indices]
        }
    
    return identities

def main():
    """主函数：Source 聚类"""
    parser = argparse.ArgumentParser(description='Source 聚类模块')
    parser.add_argument('--input-dir', type=str, default='data/source',
                        help='源图片目录（扁平或嵌套目录）')
    parser.add_argument('--output-dir', type=str, default='output/db',
                        help='输出目录')
    parser.add_argument('--eps', type=float, default=0.6,
                        help='DBSCAN eps 参数（默认0.6）')
    parser.add_argument('--min-samples', type=int, default=2,
                        help='DBSCAN min_samples 参数（默认2）')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Source 聚类模块 (阶段0)")
    print("=" * 60)
    print(f"\n参数:")
    print(f"  输入目录: {args.input_dir}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  DBSCAN eps: {args.eps}")
    print(f"  DBSCAN min_samples: {args.min_samples}")
    
    # 加载 InsightFace
    try:
        import insightface
        print("\n加载 InsightFace buffalo_l 模型...")
        app = insightface.app.FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider']
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        sys.exit(1)
    
    # 检查输入目录
    source_dir = Path(args.input_dir)
    if not source_dir.exists():
        print(f"\n✗ 输入目录不存在: {source_dir}")
        sys.exit(1)
    
    # 提取所有人脸
    faces_data, total_images = extract_all_faces(source_dir, app)
    
    if len(faces_data) == 0:
        print("\n✗ 未检测到任何人脸")
        sys.exit(1)
    
    print(f"\n✓ 共提取 {len(faces_data)} 个有效人脸")
    
    # DBSCAN 聚类
    clusters, labels, noise_indices = dbscan_clustering(
        faces_data, 
        eps=args.eps, 
        min_samples=args.min_samples
    )
    
    print(f"\n✓ 聚类完成:")
    print(f"  识别人物数: {len(clusters)}")
    print(f"  噪声点数: {len(noise_indices)}")
    
    # 构建身份库
    identities = build_identities_from_clusters(faces_data, clusters, labels)
    
    # 输出结果
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. source_faces.jsonl
    source_faces_file = output_dir / "source_faces.jsonl"
    with open(source_faces_file, 'w', encoding='utf-8') as f:
        for face in faces_data:
            f.write(json.dumps(face, ensure_ascii=False) + '\n')
    
    # 2. source_clusters.json
    clusters_output = {
        "clustering_metadata": {
            "algorithm": "DBSCAN",
            "params": {
                "eps": args.eps,
                "min_samples": args.min_samples
            },
            "total_images": total_images,
            "valid_faces": len(faces_data),
            "num_clusters": len(clusters),
            "num_noise": len(noise_indices),
            "timestamp": datetime.now().isoformat()
        },
        "clusters": [
            {
                "cluster_id": int(cluster_id),
                "label": f"person_{cluster_id + 1}",
                "member_count": len(indices),
                "members": [
                    {
                        "image_path": faces_data[i]['image_path'],
                        "face_id": faces_data[i]['face_id']
                    }
                    for i in indices
                ]
            }
            for cluster_id, indices in sorted(clusters.items())
        ],
        "noise": [
            {
                "image_path": faces_data[i]['image_path'],
                "face_id": faces_data[i]['face_id'],
                "reason": "low_similarity"
            }
            for i in noise_indices
        ]
    }
    
    source_clusters_file = output_dir / "source_clusters.json"
    with open(source_clusters_file, 'w', encoding='utf-8') as f:
        json.dump(clusters_output, f, ensure_ascii=False, indent=2)
    
    # 3. source_identities.json
    source_identities_file = output_dir / "source_identities.json"
    with open(source_identities_file, 'w', encoding='utf-8') as f:
        json.dump(identities, f, ensure_ascii=False, indent=2)
    
    print("\n" + "=" * 60)
    print("✓ 聚类完成，输出文件:")
    print(f"  - {source_faces_file}")
    print(f"  - {source_clusters_file}")
    print(f"  - {source_identities_file}")
    print("\n聚类结果:")
    for person_name, data in sorted(identities.items()):
        print(f"  {person_name}: {data['num_images']} 张图片")
    print("=" * 60)

if __name__ == "__main__":
    main()
