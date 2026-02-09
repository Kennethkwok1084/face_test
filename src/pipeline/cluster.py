import os
import glob
import json
import numpy as np
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from src.utils.storage import Storage
from src.utils.logger import setup_logger
from src.utils.config import load_config
from src.core.face_engine import FaceEngine

logger = setup_logger("Cluster")

import hashlib

def run_clustering(config):
    input_dir = config['clustering']['input_path']
    # output_path = config['clustering']['output_path'] # Legacy
    db_path = config['global'].get('db_path', 'output/db/face_data.db')
    eps = config['clustering']['params']['eps']
    min_samples = config['clustering']['params']['min_samples']
    
    logger.info(f"Starting clustering on {input_dir}")
    
    # 递归扫描所有图片
    image_paths = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                image_paths.append(os.path.join(root, file))
    
    if not image_paths:
        logger.warning("No images found in source directory.")
        return
        
    engine = FaceEngine(
        providers=config['execution'].get('execution_providers', ['CPUExecutionProvider']), # Fix: Correct config path
        det_thresh=config['clustering']['det_score_threshold']
    )
    
    storage = Storage(db_path)
    # Note: We do NOT clear data here yet. We wait until we have valid features.
    
    logger.info("Extracting features...")
    embeddings = []
    valid_images = []
    for img_path in tqdm(image_paths):
        try:
            faces = engine.detect_faces(img_path)
            if faces:
                # Assume the largest face is the target
                main_face = faces[0]
                embeddings.append(main_face['embedding'])
                
                # Generate unique face_id using hash of relative path to avoid collisions
                rel_path = os.path.relpath(img_path, input_dir)
                face_id_hash = hashlib.md5(rel_path.encode('utf-8')).hexdigest()
                
                valid_images.append({
                    'image_path': img_path,
                    'face_id': f"sf_{face_id_hash}",
                    'embedding': main_face['embedding']
                })
            else:
                logger.debug(f"No face detected in {img_path}")
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            
    if not embeddings:
        logger.error("No valid faces found for clustering. Aborting without clearing DB.")
        return

    # Now that we have new data, it's safe to clear the old data
    storage.clear_source_data()

    X = np.array(embeddings)
    
    # 3. DBSCAN Clustering
    logger.info(f"Running DBSCAN (eps={eps}, min_samples={min_samples})...")
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine').fit(X)
    labels = clustering.labels_
    
    # Fallback strategy: If all are noise (-1), treat them as individual clusters or one big cluster?
    # Better: Treat noise (-1) as individual clusters if we have very few samples
    # For now, let's just log it. If min_samples is high, many will be -1.
    
    # 4. Organize results and Save to DB
    logger.info("Saving results to database...")
    
    # Group by cluster first to calculate centers
    clusters = {}
    
    unique_labels = set(labels)
    
    # Handle Noise: if everything is noise, or we want to save noise as individual clusters
    # Current logic: Noise (-1) is skipped.
    # Improvement: If we have valid faces but DBSCAN gave all -1 (e.g. min_samples too high),
    # we might want to force them into clusters.
    
    if len(unique_labels) == 1 and -1 in unique_labels:
        logger.warning("DBSCAN found only noise. This might be due to strict parameters.")
        # Optional: Force create single-item clusters for noise?
        # For now, we adhere to DBSCAN results but warn user.
    
    for label in unique_labels:
        if label == -1:
            continue
        
        # Calculate center
        member_indices = [i for i, l in enumerate(labels) if l == label]
        cluster_embeddings = X[member_indices]
        mean_embedding = np.mean(cluster_embeddings, axis=0)
        mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        
        # Save cluster to DB
        cluster_label = f"person_{label}"
        cluster_db_id = storage.save_source_cluster(cluster_label, mean_embedding.tolist())
        clusters[label] = cluster_db_id

    # Save members
    for idx, label in enumerate(labels):
        img_info = valid_images[idx]
        if label != -1:
            cluster_db_id = clusters[label]
            storage.save_source_face(
                img_info['face_id'], 
                img_info['image_path'], 
                cluster_db_id, 
                img_info['embedding']
            )
        else:
            # Optionally save noise with cluster_id=None or special table
            pass

    logger.info(f"Clustering complete. Found {len(clusters)} clusters. Data saved to {db_path}")

    # Legacy Output (Optional, for now disabled or kept if config requires)
    # ... legacy json dump code removed for brevity ...

if __name__ == "__main__":
    cfg = load_config()
    run_clustering(cfg)
