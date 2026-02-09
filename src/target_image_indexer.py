#!/usr/bin/env python3
"""
Target 图片人脸库构建模块 (v2.0 - 图片版)
功能：
1. 批量读取混乱图片集（待分类样本）
2. 人脸检测与主体脸选择
3. Embedding 提取
4. 输出 target_faces.jsonl（可检索的人脸库，用于后续分类）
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
    """计算余弦相似度（零范数保护）"""
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def extract_face_from_image(image_path, app, face_id):
    """
    从单张图片中提取主体人脸
    
    Args:
        image_path: 图片文件路径
        app: InsightFace app 实例
        face_id: 当前face_id计数（用于跨图片唯一性）
    
    Returns:
        face_info: 包含人脸详细信息的字典，如果无人脸则返回 None
    """
    image_path = Path(image_path)
    
    try:
        # 读取图片
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"  ✗ 无法读取图片: {image_path.name}")
            return None
        
        # 人脸检测
        faces = app.get(img)
        
        # 如果检测到人脸
        if len(faces) > 0:
            # 选择主体脸
            primary_face = select_primary_face(faces, img.shape)
            
            if primary_face is not None:
                # L2 归一化 embedding
                embedding = normalize_embedding(primary_face.embedding)
                
                # 保存人脸信息（图片语义字段）
                face_info = {
                    "target_face_id": f"tif_{face_id:07d}",  # target_image_face
                    "image_path": str(image_path),
                    "image_filename": image_path.name,
                    "face_bbox": primary_face.bbox.tolist(),
                    "det_score": float(primary_face.det_score),
                    "embedding": embedding.tolist()
                }
                
                return face_info
        else:
            # 无人脸，静默跳过（避免刷屏）
            return None
    
    except Exception as e:
        print(f"  ✗ 图片处理失败 {image_path.name}: {e}")
        return None

def main():
    """主函数：构建 Target 图片人脸库"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Target 图片人脸库构建模块（待分类样本）')
    parser.add_argument('--input-dir', type=str, default='data/target_images',
                        help='目标图片目录（默认data/target_images）')
    parser.add_argument('--output-dir', type=str, default='output/db',
                        help='输出目录（默认output/db）')
    parser.add_argument('--max-images', type=int, default=0,
                        help='最大处理图片数（默认0=不限制）')
    args = parser.parse_args()
    
    # 参数合法性校验
    if args.max_images < 0:
        print(f"❌ 错误: --max-images 不能为负数（当前值: {args.max_images}）")
        sys.exit(1)
    
    print("=" * 60)
    print("Target 图片人脸库构建（待分类样本）")
    print("=" * 60)
    print(f"\n参数配置:")
    print(f"  输入目录: {args.input_dir}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  最大图片数: {args.max_images if args.max_images > 0 else '不限制'}")
    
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
    
    # 扫描 Target 图片目录
    target_images_dir = Path(args.input_dir)
    if not target_images_dir.exists():
        print(f"\n✗ Target 图片目录不存在: {target_images_dir}")
        sys.exit(1)
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = sorted([
        f for f in target_images_dir.rglob('*')  # 递归搜索子目录
        if f.is_file() and f.suffix.lower() in image_extensions
    ])
    
    if not image_files:
        print(f"\n✗ 未找到任何图片文件")
        sys.exit(1)
    
    # 限制处理数量
    if args.max_images > 0 and len(image_files) > args.max_images:
        image_files = image_files[:args.max_images]
    
    print(f"\n找到 {len(image_files)} 个图片文件")
    
    # 逐个处理图片
    all_faces = []
    face_id_counter = 0
    no_face_count = 0
    
    print("\n开始处理图片...")
    for img_path in tqdm(image_files, desc="提取人脸"):
        face_info = extract_face_from_image(img_path, app, face_id_counter)
        
        if face_info is not None:
            all_faces.append(face_info)
            face_id_counter += 1
        else:
            no_face_count += 1
    
    # 输出统计
    print("\n" + "=" * 60)
    print("处理统计:")
    print(f"  总图片数: {len(image_files)}")
    print(f"  成功提取人脸: {len(all_faces)}")
    print(f"  无人脸图片: {no_face_count}")
    print(f"  成功率: {len(all_faces) / len(image_files) * 100:.1f}%")
    
    if not all_faces:
        print("\n✗ 未提取到任何人脸，退出")
        sys.exit(1)
    
    # 保存到 JSONL
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / "target_faces.jsonl"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for face in all_faces:
                f.write(json.dumps(face, ensure_ascii=False) + '\n')
        
        print(f"\n✓ 人脸库已保存: {output_file}")
        print(f"  文件大小: {output_file.stat().st_size / 1024 / 1024:.2f} MB")
        
        # 生成元信息文件
        meta_file = output_dir / "target_faces_meta.json"
        meta_data = {
            "created_at": datetime.now().isoformat(),
            "input_dir": str(target_images_dir),
            "total_images": len(image_files),
            "total_faces": len(all_faces),
            "no_face_count": no_face_count,
            "success_rate": len(all_faces) / len(image_files),
            "embedding_dim": len(all_faces[0]['embedding']) if all_faces else 0
        }
        
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(meta_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 元信息已保存: {meta_file}")
        
    except Exception as e:
        print(f"\n✗ 保存失败: {e}")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Target 图片人脸库构建完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
