# FaceFusion Automation Pipeline - 服务器部署指南

本文档介绍如何将该项目部署到 Linux 服务器上。提供 **Docker 容器化部署** (推荐) 和 **直接部署 (Bare Metal)** 两种方式。

---

## 方式一：Docker 部署 (推荐)

Docker 部署可以屏蔽环境差异，是最省心的部署方式。

### 1. 构建镜像

在项目根目录下运行：

```bash
docker build -t face-pipeline:v1.5 .
```

### 2. 运行容器

**基础运行 (CPU 模式):**

```bash
docker run -d \
  --name face-pipeline \
  -p 8501:8501 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/output:/app/output \
  face-pipeline:v1.5
```

**参数说明:**
- `-p 8501:8501`: 将容器的 8501 端口映射到宿主机的 8501 端口。
- `-v $(pwd)/data:/app/data`: 挂载数据目录，方便在宿主机上传图片和视频。
- `-v $(pwd)/output:/app/output`: 挂载输出目录，持久化数据库和结果。

**启用 GPU 支持 (NVIDIA):**

如果您需要 CUDA 加速，请确保宿主机安装了 `nvidia-container-toolkit`，然后：

1. 修改 `requirements.txt`，将 `onnxruntime` 改为 `onnxruntime-gpu`。
2. 重新构建镜像。
3. 运行命令添加 `--gpus all`：

```bash
docker run -d --gpus all ... (其余参数同上)
```

### 3. 访问

打开浏览器访问 `http://服务器IP:8501`。

---

## 方式二：直接部署 (Bare Metal)

适用于不使用 Docker 的 Linux 服务器 (如 Ubuntu 20.04/22.04)。

### 1. 系统依赖安装

OpenCV 和 InsightFace 需要一些系统库：

```bash
sudo apt-get update
sudo apt-get install -y python3-venv build-essential libgl1 libglib2.0-0
```

### 2. Python 环境配置

建议使用 Python 3.10：

```bash
cd /path/to/face_test
python3 -m venv .venv
source .venv/bin/activate

# 升级 pip
pip install --upgrade pip

# 安装项目依赖
pip install -r requirements.txt
```

> **GPU 用户提示**: 如果有 NVIDIA 显卡，请额外安装 GPU 版 ONNX Runtime:
> `pip install onnxruntime-gpu`

### 3. 后台运行服务

推荐使用 `nohup` 或 `systemd` 保持服务常驻。

**简单方式 (nohup):**

```bash
# 赋予启动脚本权限
chmod +x run.sh

# 后台启动
nohup ./run.sh > server.log 2>&1 &

# 查看日志
tail -f server.log
```

**生产级方式 (Systemd):**

创建一个 systemd 服务文件 `/etc/systemd/system/face-pipeline.service`:

```ini
[Unit]
Description=Face Pipeline Web UI
After=network.target

[Service]
User=root
WorkingDirectory=/path/to/face_test
ExecStart=/path/to/face_test/.venv/bin/streamlit run app.py --server.port 8501
Restart=always

[Install]
WantedBy=multi-user.target
```

启用并启动服务：

```bash
sudo systemctl daemon-reload
sudo systemctl enable face-pipeline
sudo systemctl start face-pipeline
```

---

## 常见问题

### 1. 端口被占用
Streamlit 默认使用 8501 端口。如果冲突，可以在启动命令后加参数：
`streamlit run app.py --server.port 9000`

### 2. 模型下载慢
首次运行时，InsightFace 会自动下载模型文件 (`buffalo_l`) 到 `~/.insightface/models/`。
如果服务器网络受限，可以先在本地运行一次，然后将 `~/.insightface` 目录上传到服务器对应位置。

### 3. 权限问题
如果遇到 SQLite 写入错误 (`ReadOnly`), 请确保运行服务的用户对 `output/` 目录有写权限：
`chmod -R 755 output/`
