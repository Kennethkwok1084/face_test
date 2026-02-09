# FaceFusion 自动化相似度匹配与换脸评估系统

**版本:** v1.5 (SQLite + Streamlit)
**状态:** Pre-processing Pipeline Ready

## 简介
本项目旨在自动化 FaceFusion 的换脸流程，特别是前置的数据准备阶段。系统通过无监督聚类自动整理源素材 (Source)，并对目标视频 (Target) 进行人脸索引，最终基于余弦相似度生成换脸任务队列。

## 主要功能
- **Web UI 管理**: 基于 Streamlit 的可视化界面，支持素材管理、任务生成和状态监控。
- **Source 聚类**: 使用 InsightFace + DBSCAN 自动对混乱的源图片进行人脸检测与身份分组。
- **Target 索引**: 对目标视频进行抽帧和人脸特征提取，建立可搜索的向量数据库。
- **智能匹配**: 计算 Source 与 Target 的相似度，按阈值自动生成换脸任务。
- **双模运行**: 支持纯 CPU 模式（无显卡环境）和 CUDA 加速模式。
- **SQLite 存储**: 使用 SQLite 数据库统一管理所有人脸数据和任务状态。

## 快速开始

### 1. 环境准备
```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
# 或手动安装:
pip install streamlit insightface onnxruntime opencv-python numpy tqdm pandas
```

### 2. 启动 Web UI (推荐)
```bash
streamlit run app.py
```
访问浏览器显示的地址 (通常是 http://localhost:8501) 即可开始使用。

### 3. 命令行模式 (CLI)
如果您更习惯命令行，也可以使用 `main.py`：

```bash
# 1. 运行聚类 (处理 data/source)
python main.py cluster

# 2. 运行索引 (处理 data/target_videos)
python main.py index

# 3. 运行匹配
python main.py match
```

## 项目结构
```
├── app.py                  # Web UI 入口
├── main.py                 # CLI 入口
├── config/
│   └── config.yaml         # 系统配置文件
├── data/
│   ├── source/             # 源图片目录
│   └── target_videos/      # 目标视频目录
├── output/
│   └── db/
│       └── face_data.db    # SQLite 数据库
└── src/
    ├── core/               # 核心引擎 (FaceEngine)
    ├── pipeline/           # 业务逻辑 (Cluster, Indexer, Matcher)
    └── utils/              # 工具库 (Storage, Logger)
```

## 注意事项
- **CPU 模式**: 如果没有 NVIDIA 显卡，系统会自动回退到 CPU 模式。处理视频速度会较慢，建议先用短视频测试。
- **数据清理**: Web UI 或 CLI 会自动处理数据库，但如果您想完全重置，可以直接删除 `output/db/face_data.db`。
