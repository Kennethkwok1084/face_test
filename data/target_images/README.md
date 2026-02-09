# Target Images 目录

**用途：** 存放待分类的混乱图片集（未知身份的人脸照片）

## 目录结构

支持以下两种组织方式：

### 方式1：扁平结构（推荐小规模数据）
```
data/target_images/
├── img_001.jpg
├── img_002.jpg
├── img_003.png
└── ...
```

### 方式2：子目录结构（推荐大规模数据）
```
data/target_images/
├── batch_1/
│   ├── photo_a.jpg
│   └── photo_b.jpg
├── batch_2/
│   └── photo_c.png
└── ...
```

## 支持的图片格式

- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.tiff`
- `.webp`

## 处理流程

1. Day2 会递归扫描本目录下的所有图片
2. 对每张图片进行人脸检测
3. 提取主体人脸的 embedding
4. 输出到 `output/db/target_faces.jsonl`
5. Day3 会基于该文件进行自动身份分类

## 注意事项

- 确保图片质量足够（人脸清晰、正面或侧面不超过45度）
- 无人脸的图片会被自动跳过
- 多人照片只会提取主体人脸（占比最大且检测置信度最高者）
