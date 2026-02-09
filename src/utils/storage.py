import sqlite3
import json
import os
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("DB")

class Storage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        # Source Clusters Table
        c.execute('''CREATE TABLE IF NOT EXISTS source_clusters (
            cluster_id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT UNIQUE,
            representative_embedding TEXT, -- JSON string
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')

        # Source Faces Table
        c.execute('''CREATE TABLE IF NOT EXISTS source_faces (
            face_id TEXT PRIMARY KEY,
            image_path TEXT,
            cluster_id INTEGER,
            embedding TEXT, -- JSON string
            FOREIGN KEY(cluster_id) REFERENCES source_clusters(cluster_id)
        )''')

        # Target Faces Table
        c.execute('''CREATE TABLE IF NOT EXISTS target_faces (
            target_face_id TEXT PRIMARY KEY,
            video_path TEXT,
            frame_index INTEGER,
            frame_timestamp_ms INTEGER,
            face_bbox TEXT, -- JSON string [x1, y1, x2, y2]
            det_score REAL,
            embedding TEXT, -- JSON string
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')
        
        # Tasks Table
        c.execute('''CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY,
            status TEXT DEFAULT 'pending', -- pending, running, done, failed
            source_cluster_id INTEGER,
            target_face_id TEXT,
            similarity REAL,
            result_path TEXT,
            error_msg TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(source_cluster_id) REFERENCES source_clusters(cluster_id),
            FOREIGN KEY(target_face_id) REFERENCES target_faces(target_face_id)
        )''')

        conn.commit()
        conn.close()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    # --- Source Operations ---
    def save_source_cluster(self, label: str, embedding: List[float]) -> int:
        conn = self.get_connection()
        c = conn.cursor()
        try:
            c.execute("INSERT OR REPLACE INTO source_clusters (label, representative_embedding) VALUES (?, ?)",
                      (label, json.dumps(embedding)))
            cluster_id = c.lastrowid
            if cluster_id is None: # In case of replace on existing row (sqlite behavior varies, safest to query)
                 c.execute("SELECT cluster_id FROM source_clusters WHERE label=?", (label,))
                 cluster_id = c.fetchone()[0]
            conn.commit()
            return cluster_id
        finally:
            conn.close()

    def save_source_face(self, face_id: str, image_path: str, cluster_id: int, embedding: List[float]):
        conn = self.get_connection()
        c = conn.cursor()
        try:
            c.execute("INSERT OR REPLACE INTO source_faces (face_id, image_path, cluster_id, embedding) VALUES (?, ?, ?, ?)",
                      (face_id, image_path, cluster_id, json.dumps(embedding)))
            conn.commit()
        finally:
            conn.close()

    def get_all_source_clusters(self) -> List[Dict]:
        conn = self.get_connection()
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        try:
            c.execute("SELECT * FROM source_clusters")
            rows = c.fetchall()
            results = []
            for row in rows:
                cluster = dict(row)
                cluster['representative_embedding'] = json.loads(cluster['representative_embedding'])
                # Fetch members
                c2 = conn.cursor()
                c2.execute("SELECT * FROM source_faces WHERE cluster_id=?", (cluster['cluster_id'],))
                members = [dict(m) for m in c2.fetchall()]
                cluster['members'] = members
                results.append(cluster)
            return results
        finally:
            conn.close()

    # --- Target Operations ---
    def save_target_face(self, face_data: Dict):
        conn = self.get_connection()
        c = conn.cursor()
        try:
            c.execute('''INSERT OR REPLACE INTO target_faces 
                (target_face_id, video_path, frame_index, frame_timestamp_ms, face_bbox, det_score, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)''',
                (face_data['target_face_id'], face_data['video_path'], face_data['frame_index'],
                 face_data['frame_timestamp_ms'], json.dumps(face_data['face_bbox']), 
                 face_data['det_score'], json.dumps(face_data['embedding'])))
            conn.commit()
        finally:
            conn.close()

    def get_all_target_faces(self, batch_size=100):
        """Generator to yield target faces"""
        conn = self.get_connection()
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        try:
            c.execute("SELECT * FROM target_faces")
            while True:
                rows = c.fetchmany(batch_size)
                if not rows:
                    break
                for row in rows:
                    face = dict(row)
                    face['embedding'] = json.loads(face['embedding'])
                    face['face_bbox'] = json.loads(face['face_bbox'])
                    yield face
        finally:
            conn.close()

    # --- Task Operations ---
    def save_task(self, task_data: Dict):
        conn = self.get_connection()
        c = conn.cursor()
        try:
            c.execute('''INSERT OR REPLACE INTO tasks 
                (task_id, status, source_cluster_id, target_face_id, similarity)
                VALUES (?, ?, ?, ?, ?)''',
                (task_data['task_id'], task_data['status'], task_data['source']['cluster_id'],
                 task_data['target']['target_face_id'], task_data['similarity']))
            conn.commit()
        finally:
            conn.close()

    def clear_target_faces(self):
        conn = self.get_connection()
        c = conn.cursor()
        c.execute("DELETE FROM target_faces")
        conn.commit()
        conn.close()

    def clear_tasks(self):
        conn = self.get_connection()
        c = conn.cursor()
        c.execute("DELETE FROM tasks")
        conn.commit()
        conn.close()

    def clear_source_data(self):
        conn = self.get_connection()
        c = conn.cursor()
        c.execute("DELETE FROM source_faces")
        c.execute("DELETE FROM source_clusters")
        conn.commit()
        conn.close()

    def get_pending_tasks(self) -> List[Dict]:
        conn = self.get_connection()
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        try:
            c.execute("SELECT * FROM tasks WHERE status='pending' ORDER BY created_at DESC")
            rows = c.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_target_faces_count(self) -> int:
        conn = self.get_connection()
        c = conn.cursor()
        try:
            c.execute("SELECT COUNT(*) FROM target_faces")
            return c.fetchone()[0]
        finally:
            conn.close()

    def get_cluster_members(self, cluster_id: int) -> List[Dict]:
        conn = self.get_connection()
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        try:
            c.execute("SELECT * FROM source_faces WHERE cluster_id=?", (cluster_id,))
            return [dict(row) for row in rows] if (rows := c.fetchall()) else []
        finally:
            conn.close()
