import os
import glob
import json
import cv2
from tqdm import tqdm
from src.utils.storage import Storage
from src.utils.logger import setup_logger
from src.utils.config import load_config
from src.core.face_engine import FaceEngine

logger = setup_logger("Indexer")

def process_video(video_path, engine, config, storage):
    frame_interval = config['indexer']['frame_interval']
    min_face_size = config['indexer']['min_face_size']
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {video_path}")
        return 0
        
    frame_idx = 0
    count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30 # fallback
    
    pbar = tqdm(desc=f"Processing {os.path.basename(video_path)}", unit="frame")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % frame_interval == 0:
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            
            faces = engine.detect_faces(frame)
            for i, face in enumerate(faces):
                bbox = face['bbox']
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                
                if w < min_face_size[0] or h < min_face_size[1]:
                    continue
                    
                face_record = {
                    "target_face_id": f"tvf_{os.path.basename(video_path)}_{frame_idx}_{i}",
                    "video_path": video_path,
                    "frame_timestamp_ms": int(timestamp_ms),
                    "frame_index": frame_idx,
                    "face_bbox": bbox,
                    "det_score": face['det_score'],
                    "embedding": face['embedding']
                }
                storage.save_target_face(face_record)
                count += 1
        
        frame_idx += 1
        pbar.update(1)
        
    cap.release()
    pbar.close()
    return count

def run_indexing(config):
    input_dir = config['indexer']['input_path']
    # output_path = config['indexer']['output_path'] # Legacy
    db_path = config['global'].get('db_path', 'output/db/face_data.db')
    
    logger.info(f"Starting indexing on {input_dir}")
    
    video_paths = glob.glob(os.path.join(input_dir, "*.[mM][pP]4"))
    if not video_paths:
        logger.warning("No videos found in target directory.")
        return
        
    engine = FaceEngine(
        providers=config['execution'].get('execution_providers', ['CPUExecutionProvider']), # Fix: Correct config path
        det_thresh=config['indexer']['det_score_threshold']
    )
    
    # Initialize DB
    storage = Storage(db_path)
    storage.clear_target_faces() # Optional: clear old target faces? Or append? Assuming clear for now.
    
    total_faces = 0
    
    for video_path in video_paths:
        count = process_video(video_path, engine, config, storage)
        total_faces += count
            
    logger.info(f"Indexing complete. Indexed {total_faces} faces. Saved to {db_path}")

if __name__ == "__main__":
    cfg = load_config()
    run_indexing(cfg)
