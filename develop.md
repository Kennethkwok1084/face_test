# FaceFusion 自动化相似度匹配与换脸评估系统开发文档

**版本:** v1.5 (Revised)
**作者:** 小菊
**适用硬件:** NVIDIA RTX 3070 Ti (8GB VRAM)
**项目目标:** 自动化筛选高相似度人脸对，批量执行换脸，并量化评估换脸模型性能。

**v1.5 更新摘要:**
- **文档重构:** 修复了章节错位，补全了缺失的模块设计细节。
- **架构可视化:** 新增 Mermaid 数据流转图。
- **工程化规范:** 明确了项目目录结构、配置管理、日志策略及异常处理机制。
- **数据结构标准化:** 统一了 JSON/JSONL 字段定义，确保各阶段数据交互的严谨性。

---

## 1. 项目概述 (Project Overview)

本项目旨在基于开源项目 FaceFusion 进行二次开发，构建一套自动化的 "聚类-匹配-执行-评估" 管道（Pipeline）。传统换脸测试往往依赖人工预先分类人物，效率低下且主观性强。本系统采用**无监督聚类**从混乱照片集中自动识别人物身份，再通过人脸特征向量相似度从视频中匹配高质量素材，最终完成批量换脸并生成量化评估报告。

### 核心价值

- **智能聚类:** 从混乱照片集自动识别人物，无需预先手动分组。
- **视频匹配:** 基于 Embedding 相似度从视频中精准定位高质量帧。
- **硬件友好:** 采用 "生成-执行" 解耦架构，防止 8GB 显存溢出。
- **可追踪:** 全流程入库与任务状态流转，支持重跑、审计与长期部署。
- **人工介入:** 提供 GUI 工具进行聚类结果复核与手动调整。

---

## 2. 系统架构

系统采用模块化设计，分为以下核心组件：

```mermaid
graph TD
    A[Source Images] -->|Cluster| B(Source DB)
    C[Target Videos] -->|Index| D(Target DB)
    B -->|Match| E{Matcher}
    D -->|Match| E
    E -->|Generate| F[Task Queue]
    F -->|Consume| G[Executor]
    G -->|FaceFusion| H[Output Videos]
    
    subgraph Web UI [Streamlit Management]
        UI[app.py]
        UI -->|Manage| A
        UI -->|Manage| C
        UI -->|Visualize| B
        UI -->|Visualize| D
        UI -->|Control| E
        UI -->|Monitor| F
    end
```

### 2.1 模块说明

1.  **Web UI (`app.py`)**: 基于 Streamlit 的可视化管理界面，替代命令行操作。提供素材上传、流程控制、数据查看和任务监控功能。
2.  **Cluster (`src/pipeline/cluster.py`)**: 对源素材进行人脸检测与聚类，提取特征向量，存入 SQLite 数据库。
3.  **Indexer (`src/pipeline/indexer.py`)**: 扫描目标视频，按帧间隔提取人脸特征，建立可搜索的向量索引。
4.  **Matcher (`src/pipeline/matcher.py`)**: 计算 Source 与 Target 的余弦相似度，生成换脸任务。
5.  **Storage (`src/utils/storage.py`)**: SQLite 数据库抽象层，统一管理所有元数据（Source, Target, Tasks）。
6.  **Executor (`src/pipeline/executor.py`)**: (待实现) 消费任务队列，调用 FaceFusion 进行实际换脸。

---

## 3. 项目结构 (Project Structure)

```text
face_test/
├── config/
│   └── config.yaml          # 全局配置文件（阈值、路径、模型参数）
├── data/
│   ├── source/              # [Input] 混乱的源图片 (支持子目录)
│   └── target_videos/       # [Input] 目标视频
├── output/
│   ├── db/                  # [Data] SQLite 数据库 (face_data.db)
│   ├── tasks/               # [Data] 任务队列 (DB 中 tasks 表)
│   ├── results/             # [Output] 换脸结果视频
│   └── reports/             # [Output] 评估报告
├── src/
│   ├── core/                # 核心算法 (检测, 识别, 聚类)
│   ├── pipeline/            # 各阶段流程控制 (indexer, matcher, runner)
│   └── utils/               # 通用工具 (IO, Log, Visualization)
├── app.py                   # Web UI 入口
├── main.py                  # CLI 入口
└── requirements.txt         # 依赖列表
```

---

## 4. 详细模块设计 (Module Design)

**数据存储架构变更说明 (v1.5+):**
所有中间数据（Source Clusters, Source Faces, Target Faces, Tasks）均存储于 `output/db/face_data.db` (SQLite)，不再依赖 JSON/JSONL 文件作为主存储。

### 4.1 Source 聚类模块 (src/pipeline/cluster.py)

**输入:** `data/source/` (支持多层子目录递归扫描)
**输出:** SQLite (`source_clusters`, `source_faces` 表)

**流程:**
1.  **递归扫描:** 遍历 `data/source` 及其子目录下所有图片。
2.  **特征提取:** 使用 InsightFace (Buffalo_l) 提取人脸 embedding。
    - **ID生成策略:** `sf_` + `MD5(relative_path)`，确保文件名重复时 ID 唯一。
3.  **数据清洗:** 仅当成功提取到特征后，才清空数据库中的旧数据，防止误删。
4.  **聚类:** 使用 DBSCAN 算法 (`eps=0.5`, `min_samples=1`) 对特征进行聚类。
    - `min_samples=1` 确保即使单张照片也能形成独立身份。
5.  **入库:** 将聚类中心 (Cluster Center) 和成员 (Members) 存入 SQLite。

### 4.2 Target 索引模块 (src/pipeline/indexer.py)

**输入:** `data/target_videos/*.mp4`
**输出:** SQLite (`target_faces` 表)

**流程:**
1.  **视频扫描:** 遍历目标目录下的视频文件。
2.  **抽帧检测:** 按 `config.yaml` 定义的 `frame_interval` (如 30 帧) 进行抽样。
3.  **特征入库:** 检测人脸并提取 embedding，存入 `target_faces` 表。
    - 记录 `video_path`, `frame_index`, `timestamp`, `bbox`, `embedding`。

### 4.3 匹配模块 (src/pipeline/matcher.py)

**输入:** SQLite (`source_clusters`, `target_faces`)
**输出:** SQLite (`tasks` 表)

**流程:**
1.  **加载源:** 从数据库加载所有 Source Cluster 的中心特征。
2.  **流式匹配:** 批量读取 Target Face (避免内存溢出)，计算与所有 Source Cluster 的余弦相似度。
3.  **任务生成:** 若相似度 > `similarity_threshold` (如 0.4)，则生成一条待处理任务。
    - 任务状态: `pending`
    - 记录: `source_cluster_id`, `target_face_id`, `similarity`。

---

## 5. 配置说明 (Configuration)

文件: `config/config.yaml`

```yaml
global:
  db_path: "output/db/face_data.db" # SQLite 数据库路径

execution:
  execution_providers: ["cuda", "cpu"] # 优先使用 CUDA，失败自动回退 CPU
  
clustering:
  params:
    eps: 0.5
    min_samples: 1 # 允许单张图片成组
```

    "algorithm": "DBSCAN",
    "params": {"eps": 0.6, "min_samples": 2},
    "total_images": 245,
    "valid_faces": 238,
    "num_clusters": 6
  },
  "clusters": [
    {
      "cluster_id": 1,
      "label": "person_1",
      "representative_embedding": [...],  // 聚类中心或质量最高的脸的特征向量
      "members": [
        {"image_path": "data/source/img_00045.jpg", "face_id": "sf_000045", "score": 0.98},
        {"image_path": "data/source/img_00123.jpg", "face_id": "sf_000123", "score": 0.95}
      ]
    }
  ]
}
```

### 4.2 Target 视频索引模块 (src/pipeline/indexer.py)

**输出文件:** `output/db/target_faces.jsonl`

每一行代表视频中的一张人脸（Target Face）：

```json
{
  "target_face_id": "tvf_video01_00120", 
  "video_path": "data/target_videos/interview.mp4",
  "frame_timestamp_ms": 4000,
  "frame_index": 120,
  "face_bbox": [100, 200, 300, 400],
  "det_score": 0.99,
  "embedding": [0.12, -0.05, ...]  // 512维向量
}
```

**关键策略:**
- **抽帧频率:** 推荐 1fps 或使用场景切换检测 (Scene Detection)。
- **质量过滤:** `det_score < 0.5` 或人脸尺寸小于 `64x64` 的帧直接丢弃。

### 阶段 2：匹配与标记 (Matcher & Labeler)
- **输入:** Source 身份库 (SQLite) + Target 视频人脸库 (SQLite)
- **逻辑:** 计算余弦相似度 -> 阈值过滤 -> 生成任务。
- **输出:** SQLite `tasks` 表
- **注意:** Runner/Executor 必须直接读取 SQLite 数据库获取任务，不再生成中间的 JSONL 文件。

### 阶段 3：批处理执行 (Executor)
- **输入:** SQLite `tasks` 表 (状态为 `pending`)
- **逻辑:** 任务领取 -> FaceFusion (Headless) -> 状态更新 (`running` -> `done`/`failed`)。
- **输出:** 换脸视频 + 数据库状态更新。

### 4.5 评估模块 (src/pipeline/evaluator.py)

**功能:** 验证换脸后的身份一致性。

**输出文件:** `output/reports/evaluation_report.csv`

| Task ID | Source ID | Target Video | Mean Similarity | Std Dev | Pass Rate (>0.6) | Status |
|---------|-----------|--------------|-----------------|---------|------------------|--------|
| 001     | person_1  | vid_01.mp4   | 0.78            | 0.02    | 92%              | Pass   |
| 002     | person_2  | vid_02.mp4   | 0.45            | 0.10    | 15%              | Fail   |

### 4.6 GUI 管理工具 (tools/gui_manager.py)

**功能:**
- **Cluster Review:** 查看聚类结果，支持 Drag & Drop 合并人物，右键删除噪音。
- **Match Review:** 左右分栏预览 Source 图片与 Target 视频帧，人工确认是否执行。

---

## 5. 工程化规范 (Engineering Standards)

### 5.1 配置管理
所有可变参数应提取至 `config/config.yaml`，禁止硬编码。
```yaml
clustering:
  eps: 0.6
  min_samples: 2
matching:
  similarity_threshold: 0.40
execution:
  max_retries: 3
  gpu_ids: [0]
```

### 5.2 日志策略
- 使用 Python `logging` 模块。
- **Console:** 输出 INFO 级别，显示进度条 (tqdm)。
- **File:** `logs/app.log` 记录 DEBUG 级别详细信息。
- **Task Log:** 每个任务执行时，保留 FaceFusion 的 stdout/stderr 到 `logs/tasks/<task_id>.log`，便于排查 Core 内部错误。

### 5.3 异常处理
- **视频读取错误:** 捕获 OpenCV 异常，标记该 Target Video 为损坏，跳过处理。
- **OOM (Out Of Memory):** 捕获 CUDA OOM 错误，尝试清空缓存或降低并发数重试。
- **任务超时:** 设置子进程超时时间（如 10 分钟），防止僵死进程阻塞队列。

---

## 6. 环境与依赖 (Environment)

**核心依赖:**
```bash
pip install insightface onnxruntime-gpu opencv-python numpy tqdm pyyaml
```

**注意:**
- 确保 CUDA 11.8/12.x 与 onnxruntime-gpu 版本匹配。
- FaceFusion 环境需单独配置，本系统作为调度层调用 FaceFusion 入口。
