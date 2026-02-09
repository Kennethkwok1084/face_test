#!/bin/bash

# 获取脚本所在目录
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

# 检查虚拟环境是否存在
if [ ! -d ".venv" ]; then
    echo "正在创建虚拟环境..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo "正在安装依赖..."
    pip install -r requirements.txt
else
    source .venv/bin/activate
fi

# 创建必要的输出目录
mkdir -p output/db output/tasks output/results output/reports

echo "正在启动 Face Pipeline Web UI..."
echo "访问地址: http://localhost:8501"

# 启动 Streamlit
streamlit run app.py --server.address=0.0.0.0
