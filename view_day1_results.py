#!/usr/bin/env python3
"""
Day1 结果查看器
快速查看 Day1 的输出结果
"""

import json
from pathlib import Path

def main():
    print("=" * 70)
    print("Day1 结果查看")
    print("=" * 70)
    
    # 读取 embeddings
    json_path = Path("output/day1_results/source_embeddings.json")
    
    if not json_path.exists():
        print("✗ 未找到结果文件，请先运行 day1_feature_extraction.py")
        return
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\n【基本信息】")
    print(f"  时间戳: {data['timestamp']}")
    print(f"  模型: {data['model']}")
    print(f"  图片数量: {data['num_images']}")
    
    print(f"\n【处理详情】")
    embeddings = data['embeddings']
    
    for idx, (img_name, img_data) in enumerate(embeddings.items(), 1):
        print(f"\n{idx}. {img_name}")
        print(f"   路径: {img_data['path']}")
        print(f"   检测人脸数: {img_data['num_faces']}")
        print(f"   检测分数: {img_data['det_score']:.4f}")
        print(f"   推理耗时: {img_data['inference_time']:.3f}秒")
        print(f"   BBox: {img_data['bbox']}")
        
        # Embedding 统计
        emb = img_data['embedding']
        print(f"   Embedding: 维度={len(emb)}, "
              f"范围=[{min(emb):.4f}, {max(emb):.4f}]")
    
    # 计算相似度矩阵
    print(f"\n【相似度矩阵】")
    names = list(embeddings.keys())
    if len(names) >= 2:
        import numpy as np
        
        def cosine_sim(v1, v2):
            v1 = np.array(v1)
            v2 = np.array(v2)
            return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        
        print("\n相似度 (余弦相似度):")
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                emb1 = embeddings[names[i]]['embedding']
                emb2 = embeddings[names[j]]['embedding']
                sim = cosine_sim(emb1, emb2)
                print(f"  {names[i][:20]:20s} <-> {names[j][:20]:20s}: {sim:.4f}")
    
    print("\n" + "=" * 70)
    print("✓ 查看完成")
    print("=" * 70)

if __name__ == "__main__":
    main()
