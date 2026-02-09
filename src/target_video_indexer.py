#!/usr/bin/env python3
"""
Target 视频人脸库构建模块 (v1.3 架构)
功能：
1. 视频抽帧（按时间间隔或固定帧数）
2. 人脸检测与主体脸选择
3. Embedding 提取
4. 输出 target_faces.jsonl（可检索的人脸库）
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
    """计算余弦相似度"""
    vec1 = vec1.flatten()
    vec2 = vec2.flatten()
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def filter_primary_person(faces_list, similarity_threshold=0.5, max_faces_for_clustering=500):
    """
    过滤出视频中的主要人物，丢弃偶尔出现的其他人脸
    
    使用改进的聚类算法：
    1. 计算所有人脸对之间的相似度矩阵
    2. 找到每个簇的中心点（平均embedding）
    3. 基于与中心点的相似度重新分配样本
    4. 返回最大簇（主要人物）
    
    Args:
        faces_list: 从视频中提取的所有人脸列表
        similarity_threshold: 判定为同一人的相似度阈值
        max_faces_for_clustering: 聚类人脸数上限，超过则跳过过滤（防止O(n²)内存爆炸）
    
    Returns:
        filtered_faces: 只包含主要人物的人脸列表
    """
    if len(faces_list) == 0:
        return []
    
    if len(faces_list) == 1:
        return faces_list
    
    # 提取所有 embeddings
    embeddings = np.array([np.array(face['embedding']) for face in faces_list])
    n = len(embeddings)
    
    # O(n²) 内存保护：人脸数过多时跳过聚类（防止长视频OOM）
    if n > max_faces_for_clustering:
        print(f"  ⚠️  警告: 人脸数({n})超过聚类上限({max_faces_for_clustering})，跳过主人物过滤")
        return faces_list

    
    # 计算相似度矩阵
    similarity_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            similarity_matrix[i, j] = sim
            similarity_matrix[j, i] = sim
    
    # 初始聚类：贪心方法
    clusters = []
    assigned = [False] * n
    
    for i in range(n):
        if assigned[i]:
            continue
        
        # 创建新簇
        cluster = [i]
        assigned[i] = True
        
        # 找到与当前人脸相似的其他人脸
        for j in range(i + 1, n):
            if assigned[j]:
                continue
            
            if similarity_matrix[i, j] >= similarity_threshold:
                cluster.append(j)
                assigned[j] = True
        
        clusters.append(cluster)
    
    # 改进：对每个簇计算中心点，重新评估边界样本
    refined_clusters = []
    for cluster in clusters:
        if len(cluster) == 1:
            refined_clusters.append(cluster)
            continue
        
        # 计算簇中心（平均embedding）
        cluster_embeddings = embeddings[cluster]
        center = cluster_embeddings.mean(axis=0)
        norm = np.linalg.norm(center)
        if norm > 1e-8:  # 零范数保护：防止除零产生nan
            center = center / norm
        else:
            # 极端情况：所有embedding平均后为零向量，保留原簇
            refined_clusters.append(cluster)
            continue
        
        # 重新评估：保留与中心相似度高于阈值的样本
        refined_cluster = []
        for idx in cluster:
            sim_to_center = cosine_similarity(embeddings[idx], center)
            if sim_to_center >= similarity_threshold * 0.8:  # 放宽阈值避免过度过滤
                refined_cluster.append(idx)
        
        if refined_cluster:  # 防止空簇
            refined_clusters.append(refined_cluster)
    
    # 空序列保护：若所有簇都被过滤空，保留原列表
    if not refined_clusters:
        return faces_list
    
    # 找到最大的簇（出现次数最多的人）
    largest_cluster = max(refined_clusters, key=len)
    
    # 只保留最大簇的人脸
    filtered_faces = [faces_list[idx] for idx in largest_cluster]
    
    # 如果过滤掉了一些人脸，输出提示
    if len(filtered_faces) < len(faces_list):
        removed_count = len(faces_list) - len(filtered_faces)
        print(f"  ⚠️  过滤掉 {removed_count} 个非主要人物的人脸 (保留 {len(filtered_faces)}/{len(faces_list)})")
    
    return filtered_faces

def extract_faces_from_video(video_path, app, fps_sample=1.0, max_frames=None, start_face_id=0, det_threshold=0.5, input_base_dir=None):
    """
    从视频中提取人脸
    
    Args:
        video_path: 视频文件路径
        app: InsightFace app 实例
        fps_sample: 每秒采样帧数（例如1.0表示每秒1帧，2.0表示每秒2帧）
        max_frames: 最大提取帧数（None表示不限制）
        start_face_id: 起始face_id计数（用于跨视频唯一性）
        det_threshold: 人脸检测置信度阈值（默认0.5）
        input_base_dir: 输入基准目录（用于计算相对路径）
    
    Returns:
        faces_list: 包含人脸详细信息的列表
    """
    faces_list = []
    video_path = Path(video_path)
    
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"  ✗ 无法打开视频: {video_path.name}")
            return faces_list
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps == 0 or total_frames == 0:
            print(f"  ✗ 视频信息无效: {video_path.name}")
            cap.release()
            return faces_list
        
        print(f"\n处理视频: {video_path.name}")
        # 计算抽帧间隔（根据fps和fps_sample）
        frame_interval = max(1, int(fps / fps_sample)) if fps_sample > 0 else 30
        
        print(f"  分辨率: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        print(f"  帧率: {fps:.2f} FPS")
        print(f"  总帧数: {total_frames}")
        print(f"  采样率: {fps_sample} 帧/秒 (间隔 {frame_interval} 帧)")
        
        frame_count = 0
        extracted_count = 0
        face_id_counter = start_face_id  # 使用传入的起始ID
        
        # 计算预期处理的帧数
        expected_frames = total_frames // frame_interval
        if max_frames:
            expected_frames = min(expected_frames, max_frames)
        
        pbar = tqdm(total=expected_frames, desc=f"  提取 {video_path.name}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 按间隔抽帧
            if frame_count % frame_interval == 0:
                if max_frames and extracted_count >= max_frames:
                    break
                
                try:
                    # 人脸检测
                    faces = app.get(frame)
                    
                    # 如果检测到人脸
                    if len(faces) > 0:
                        # 选择主体脸
                        primary_face = select_primary_face(faces, frame.shape)
                        
                        if primary_face is not None:
                            # 质量过滤：跳过低置信度人脸 (develop.md:50)
                            if primary_face.det_score < det_threshold:
                                continue
                            
                            # L2 归一化 embedding
                            embedding = normalize_embedding(primary_face.embedding)
                            
                            # 计算时间戳（毫秒）
                            timestamp_ms = int((frame_count / fps) * 1000)
                            
                            # 计算相对路径（develop.md:133）
                            if input_base_dir:
                                try:
                                    relative_video_path = str(video_path.relative_to(input_base_dir.parent))
                                except ValueError:
                                    relative_video_path = str(video_path)
                            else:
                                relative_video_path = str(video_path)
                            
                            # 保存人脸信息（删除 face_index 字段，develop.md:45）
                            face_info = {
                                "target_face_id": f"tvf_{face_id_counter:07d}",
                                "video_path": relative_video_path,
                                "frame_timestamp_ms": timestamp_ms,
                                "frame_index": frame_count,
                                "face_bbox": primary_face.bbox.tolist(),
                                "det_score": float(primary_face.det_score),
                                "embedding": embedding.tolist()
                            }
                            
                            faces_list.append(face_info)
                            face_id_counter += 1
                
                except Exception as e:
                    print(f"\n  警告: 帧 {frame_count} 处理失败 - {e}")
                
                extracted_count += 1
                pbar.update(1)
            
            frame_count += 1
        
        pbar.close()
        cap.release()
        
        print(f"  ✓ 提取完成: {len(faces_list)} 个人脸")
        
    except Exception as e:
        print(f"  ✗ 视频处理失败: {e}")
    
    return faces_list

def main():
    """主函数：构建 Target 视频人脸库"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Target 视频人脸库构建模块 (develop.md v1.4)')
    parser.add_argument('--fps-sample', type=float, default=1.0,
                        help='每秒采样帧数（例如1.0表示每秒1帧，默认1.0）')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='每个视频最大提取帧数（默认0表示不限制）')
    parser.add_argument('--det-threshold', type=float, default=0.5,
                        help='人脸检测置信度阈值（默认0.5，develop.md:50）')
    parser.add_argument('--similarity-threshold', type=float, default=0.5,
                        help='人脸聚类相似度阈值（默认0.5，仅用于--primary-only）')
    parser.add_argument('--primary-only', action='store_true',
                        help='只保留视频中的主人物人脸，丢弃其他人（默认: 保留所有人脸）')
    parser.add_argument('--input-dir', type=str, default='data/target_videos',
                        help='目标视频目录（默认data/target_videos）')
    parser.add_argument('--output-dir', type=str, default='output/db',
                        help='输出目录（默认output/db）')
    args = parser.parse_args()
    
    # 参数合法性校验
    if args.fps_sample <= 0:
        print(f"❌ 错误: --fps-sample 必须大于0（当前值: {args.fps_sample}）")
        sys.exit(1)
    
    if args.max_frames < 0:
        print(f"❌ 错误: --max-frames 不能为负数（当前值: {args.max_frames}）")
        sys.exit(1)
    
    if not (0 < args.det_threshold <= 1.0):
        print(f"❌ 错误: --det-threshold 必须在(0,1]范围内（当前值: {args.det_threshold}）")
        sys.exit(1)
    
    if not (0 < args.similarity_threshold <= 1.0):
        print(f"❌ 错误: --similarity-threshold 必须在(0,1]范围内（当前值: {args.similarity_threshold}）")
        sys.exit(1)
    
    print("=" * 60)
    print("Target 视频人脸库构建 (develop.md v1.4)")
    print("=" * 60)
    print(f"\n参数配置:")
    print(f"  采样率: {args.fps_sample} 帧/秒")
    print(f"  最大帧数: {args.max_frames if args.max_frames > 0 else '不限制'}")
    print(f"  质量阈值: {args.det_threshold} (det_score)")
    print(f"  相似度阈值: {args.similarity_threshold} (仅用于主人物过滤)")
    print(f"  输入目录: {args.input_dir}")
    print(f"  输出目录: {args.output_dir}")
    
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
    
    # 扫描 Target 视频目录
    target_videos_dir = Path(args.input_dir)
    if not target_videos_dir.exists():
        print(f"\n✗ Target 视频目录不存在: {target_videos_dir}")
        sys.exit(1)
    
    # 支持的视频格式
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
    video_files = sorted([
        f for f in target_videos_dir.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    ])
    
    if not video_files:
        print(f"\n✗ 未找到任何视频文件")
        sys.exit(1)
    
    print(f"\n找到 {len(video_files)} 个视频文件")
    
    # 处理每个视频（维护全局face_id计数器）
    all_faces = []
    global_face_id_counter = 0
    input_base_dir = Path(args.input_dir)
    
    for video_file in video_files:
        # 将 max_frames=0 转换为 None 表示不限制
        max_frames_param = None if args.max_frames == 0 else args.max_frames
        faces = extract_faces_from_video(
            video_file,
            app,
            fps_sample=args.fps_sample,
            max_frames=max_frames_param,
            start_face_id=global_face_id_counter,
            det_threshold=args.det_threshold,
            input_base_dir=input_base_dir
        )
        
        # 更新全局计数器
        global_face_id_counter += len(faces)
        
        # 根据参数决定是否过滤主人物
        if args.primary_only and len(faces) > 0:
            faces = filter_primary_person(faces, similarity_threshold=args.similarity_threshold)
        
        all_faces.extend(faces)
    
    # 保存 Target 人脸库
    if len(all_faces) == 0:
        print("\n✗ 未检测到任何人脸")
        sys.exit(1)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    target_faces_file = output_dir / "target_faces.jsonl"
    with open(target_faces_file, 'w', encoding='utf-8') as f:
        for face in all_faces:
            f.write(json.dumps(face, ensure_ascii=False) + '\n')
    
    # 验证ID唯一性
    face_ids = [face['target_face_id'] for face in all_faces]
    unique_ids = set(face_ids)
    
    print("\n" + "=" * 60)
    print(f"✓ Target 人脸库已保存: {target_faces_file}")
    print(f"  总视频数: {len(video_files)}")
    print(f"  总人脸数: {len(all_faces)}")
    print(f"  唯一ID数: {len(unique_ids)}")
    
    if len(unique_ids) != len(all_faces):
        print(f"  ⚠️  警告: 检测到 {len(all_faces) - len(unique_ids)} 个重复ID！")
    else:
        print(f"  ✓ ID唯一性验证通过")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
