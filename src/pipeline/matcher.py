import json
import os
import numpy as np
from tqdm import tqdm
from src.utils.logger import setup_logger
from src.utils.config import load_config

import uuid
import numpy as np
from src.utils.storage import Storage
from src.utils.logger import setup_logger
from src.utils.config import load_config

logger = setup_logger("Matcher")

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

def run_matching(config):
    # source_path = config['matching']['source_db_path'] # Legacy
    # target_path = config['matching']['target_db_path'] # Legacy
    # output_path = config['matching']['output_path']    # Legacy
    db_path = config['global'].get('db_path', 'output/db/face_data.db')
    threshold = config['matching']['similarity_threshold']
    
    logger.info(f"Starting matching...")
    
    storage = Storage(db_path)
    
    # 1. Load Source Clusters from DB
    source_clusters = storage.get_all_source_clusters()
    if not source_clusters:
        logger.error("No source clusters found in DB.")
        return

    logger.info(f"Loaded {len(source_clusters)} source clusters.")
    
    # 2. Process Target Faces from DB (Streaming)
    logger.info("Matching against target faces...")
    matched_count = 0
    storage.clear_tasks() # Clear old tasks
    
    # Using generator to avoid loading all targets into memory
    target_faces_gen = storage.get_all_target_faces(batch_size=500)
    
    for target_face in target_faces_gen:
        target_emb = np.array(target_face['embedding'])
        
        # Compare with each source cluster
        best_sim = -1.0
        best_cluster = None
        
        for cluster in source_clusters:
            source_emb = np.array(cluster['representative_embedding'])
            sim = cosine_similarity(source_emb, target_emb)
            
            if sim > best_sim:
                best_sim = sim
                best_cluster = cluster
                
        if best_sim >= threshold and best_cluster:
            # Create Task
            task = {
                "task_id": str(uuid.uuid4()),
                "status": "pending",
                "source": {
                    "cluster_id": best_cluster['cluster_id']
                },
                "target": {
                    "target_face_id": target_face['target_face_id']
                },
                "similarity": float(best_sim)
            }
            storage.save_task(task)
            matched_count += 1

    logger.info(f"Matching complete. Generated {matched_count} tasks. Saved to {db_path} (Table: tasks)")

if __name__ == "__main__":
    cfg = load_config()
    run_matching(cfg)
