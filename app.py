import streamlit as st
import os
import cv2
import pandas as pd
import glob
from src.utils.config import load_config
from src.utils.storage import Storage
from src.pipeline import cluster, indexer, matcher

st.set_page_config(page_title="FaceFusion 自动化工作流", layout="wide")

# 加载配置
CONFIG_PATH = "config/config.yaml"
if not os.path.exists(CONFIG_PATH):
    st.error(f"未找到配置文件: {CONFIG_PATH}")
    st.stop()

config = load_config(CONFIG_PATH)
db_path = config['global'].get('db_path', 'output/db/face_data.db')
storage = Storage(db_path)

# 侧边栏导航
st.sidebar.title("FaceFusion 工作流")
page = st.sidebar.radio("导航", ["仪表盘", "源素材管理 (Source)", "目标视频管理 (Target)", "任务与匹配 (Tasks)", "系统设置"])

if page == "仪表盘":
    st.title("仪表盘")
    st.markdown("欢迎使用 FaceFusion 自动化相似度匹配与换脸评估系统。")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("源人物聚类数 (Source Clusters)", len(storage.get_all_source_clusters()))
    with col2:
        st.metric("已索引目标人脸数 (Indexed Faces)", storage.get_target_faces_count()) 
    with col3:
        st.metric("待处理任务数 (Pending Tasks)", len(storage.get_pending_tasks()))

elif page == "源素材管理 (Source)":
    st.title("源素材管理 (Source)")
    
    st.header("1. 上传源图片")
    uploaded_files = st.file_uploader("上传源人物的图片 (建议多张不同角度)", accept_multiple_files=True, type=['jpg', 'png', 'jpeg'])
    
    if uploaded_files:
        save_dir = config['clustering']['input_path']
        os.makedirs(save_dir, exist_ok=True)
        for uploaded_file in uploaded_files:
            file_path = os.path.join(save_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"已上传 {len(uploaded_files)} 个文件到 {save_dir}")
        
    st.header("2. 执行聚类")
    st.info("系统将自动检测人脸并根据相似度进行分组 (Clustering)。")
    if st.button("开始聚类 (Run Clustering)"):
        with st.spinner("正在对源图片进行聚类..."):
            cluster.run_clustering(config)
        st.success("聚类完成！")
        st.rerun()
        
    st.header("3. 查看聚类结果")
    clusters = storage.get_all_source_clusters()
    if clusters:
        for c in clusters:
            with st.expander(f"人物分组 {c['label']} (ID: {c['cluster_id']})"):
                members = storage.get_cluster_members(c['cluster_id'])
                if members:
                    cols = st.columns(min(len(members), 5))
                    for idx, member in enumerate(members):
                        img_path = member['image_path']
                        if os.path.exists(img_path):
                            # Try to open image to verify it's valid
                            try:
                                from PIL import Image
                                Image.open(img_path).verify()
                                cols[idx % 5].image(img_path, caption=os.path.basename(img_path), width=150)
                            except Exception:
                                cols[idx % 5].error(f"损坏: {os.path.basename(img_path)}")
                        else:
                            cols[idx % 5].warning(f"丢失: {img_path}")
                else:
                    st.write("该分组下没有图片。")
    else:
        st.info("暂无聚类结果。请上传图片并运行聚类。")

elif page == "目标视频管理 (Target)":
    st.title("目标视频管理 (Target)")
    
    st.header("1. 目标视频列表")
    target_dir = config['indexer']['input_path']
    st.write(f"视频目录: `{target_dir}`")
    
    # 简单的文件列表
    videos = glob.glob(os.path.join(target_dir, "*.[mM][pP]4"))
    st.write(f"发现 {len(videos)} 个视频文件。")
    if not videos:
        st.warning(f"请将目标视频放入 `{target_dir}` 目录中。")
    
    st.header("2. 执行索引")
    st.info("系统将扫描视频，按帧间隔提取人脸特征并建立索引。")
    if st.button("开始索引 (Run Indexing) - 可能较慢"):
        with st.spinner("正在索引视频..."):
            indexer.run_indexing(config)
        st.success("索引完成！")
        st.rerun()
        
    st.header("3. 已索引人脸预览")
    # 分页或采样显示
    limit = st.slider("显示数量", 10, 100, 20)
    
    faces_gen = storage.get_all_target_faces(batch_size=limit)
    faces = []
    try:
        # 只取第一批
        for f in faces_gen:
            faces.append(f)
            if len(faces) >= limit:
                break
    except StopIteration:
        pass
        
    if faces:
        df = pd.DataFrame(faces)
        # 转换列名以更友好显示
        display_df = df[['target_face_id', 'video_path', 'frame_timestamp_ms', 'det_score']].copy()
        display_df.columns = ['人脸ID', '来源视频', '时间戳(ms)', '检测置信度']
        st.dataframe(display_df)
    else:
        st.info("暂无索引数据。")

elif page == "任务与匹配 (Tasks)":
    st.title("任务与匹配 (Tasks)")
    
    st.header("1. 执行匹配")
    st.markdown("根据**余弦相似度**将源人物 (Source) 与目标视频人脸 (Target) 进行配对。")
    
    current_threshold = config['matching']['similarity_threshold']
    threshold = st.slider("相似度阈值 (Similarity Threshold)", 0.0, 1.0, current_threshold, help="值越高，匹配越严格")
    
    if st.button("开始匹配 (Run Matching)"):
        # 临时更新配置中的阈值
        config['matching']['similarity_threshold'] = threshold
        with st.spinner("正在进行特征匹配..."):
            matcher.run_matching(config)
        st.success("匹配完成！")
        st.rerun()
        
    st.header("2. 任务队列")
    tasks = storage.get_pending_tasks()
    
    if tasks:
        st.markdown(f"共 **{len(tasks)}** 个待处理任务。")
        df = pd.DataFrame(tasks)
        display_df = df[['task_id', 'status', 'similarity', 'created_at']].copy()
        display_df.columns = ['任务ID', '状态', '相似度', '创建时间']
        st.dataframe(display_df)
        
        if st.button("清空所有任务"):
            storage.clear_tasks()
            st.success("任务队列已清空")
            st.rerun()
    else:
        st.info("暂无待处理任务。")

elif page == "系统设置":
    st.title("系统设置")
    st.markdown("当前配置文件内容 (`config/config.yaml`)：")
    st.code(open(CONFIG_PATH).read(), language='yaml')
    st.warning("如需修改配置，请直接编辑 `config/config.yaml` 文件并重启服务。")
