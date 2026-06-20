# 钓鱼URL检测系统

基于深度学习的钓鱼URL检测模型与信息安全插件，结合 **DistilBERT + 字符级嵌入** 的混合神经网络架构，提供 Flask API 和 Chrome 浏览器扩展两种部署形态。

## 项目结构

```
phishing-detection/
├── data/
│   ├── raw/                          # 原始数据集
│   │   └── PhiUSIIL_Phishing_URL_Dataset.csv
│   └── processed/                    # 预处理后的训练/验证/测试集
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
├── models/
│   ├── distilbert_tiny/
│   │   └── phish_detector.pth        # 训练好的 PyTorch 模型权重
│   ├── onnx/
│   │   └── phish_detector.onnx       # 导出的 ONNX 推理模型
│   └── roc_curve.png                 # ROC 曲线图
├── plugins/
│   ├── flask_api/
│   │   ├── app.py                    # Flask REST API 服务
│   │   └── test_api.py               # API 测试脚本
│   └── chrome_ext/
│       ├── manifest.json             # Chrome 扩展配置 (Manifest V3)
│       ├── background.js             # 后台 Service Worker
│       ├── popup.html                # 弹窗界面
│       ├── popup.js                  # 弹窗逻辑
│       └── icons/                    # 扩展图标 (16/48/128px)
├── src/
│   ├── data_process.py               # 数据加载、清洗与划分
│   ├── model.py                      # 模型定义
│   ├── train.py                      # 训练脚本
│   ├── evaluate.py                   # 评估脚本 (包含 XGBoost 基线 & 消融实验)
│   └── export_onnx.py                # 模型导出为 ONNX 格式
└── requirements.txt
```

## 技术架构

### 模型设计

采用 **LightweightPhishDetector** 混合架构：

1. **DistilBERT 词嵌入分支** — 使用 `distilbert-base-uncased-finetuned-sst-2-english`，冻结前 50% 的 Transformer 层以降低参数量，提取 URL 的语义信息
2. **字符级嵌入分支** — 将 URL 字符转为 ASCII 码序列（最大长度 128），通过独立的 `nn.Embedding(256, 128)` 处理，捕获 URL 的结构特征（如特殊符号、编码模式）
3. **特征融合** — 将 768 维的 BERT [CLS] 向量与 128 维字符嵌入拼接，经线性层映射到 256 维后进入二分类头

### 评估基线

| 方法 | 说明 |
|------|------|
| **LightweightPhishDetector** | 本项目的混合深度学习模型 |
| **字符嵌入消融** | 仅使用字符级分支，验证结构特征的有效性 |
| **词嵌入消融** | 仅使用 DistilBERT 分支，验证语义特征的有效性 |
| **XGBoost 基线** | 基于 18 维手工特征的传统机器学习分类器 |

手工特征包括：URL 长度、域名段数、特殊字符频率 (`@` `%` `-` `_` `?` `&` `=`)、是否为 IP 域名、路径段数、端口数、关键词标识 (login / verify / upgrade / bank / pay / account)

### 推理管线

Flask API 在推理时对 URL 进行钓鱼特征增强预处理，注入标记前缀引导模型注意力：

- `[PHISH_KEYWORD:<keyword>]` — 检测到钓鱼关键词
- `[FAKE_DOMAIN]` — 检测到仿冒域名模式
- `[ABNORMAL_PORT]` — 检测到非标准端口

分类阈值 `PHISH_THRESHOLD = 0.3`，偏向召回率（宁可误报，尽量减少漏判），可根据实际场景调整。

## 快速开始

### 环境要求

- Python 3.8+
- CUDA（可选，用于 GPU 训练加速）

### 安装依赖

```bash
pip install -r requirements.txt
```

`requirements.txt`：

| 包 | 版本 | 用途 |
|---|---|---|
| torch | 2.0.1 | 深度学习框架 |
| transformers | 4.30.0 | DistilBERT 模型与分词器 |
| onnxruntime | 1.15.0 | ONNX 推理引擎 |
| flask | 2.3.0 | REST API |
| pandas | 2.0.0 | 数据处理 |
| scikit-learn | 1.2.0 | 评估指标与数据划分 |

训练和评估还需安装：

```bash
pip install xgboost matplotlib seaborn tqdm onnx flask-cors
```

### 数据准备

1. 下载 [PhiUSIIL Phishing URL Dataset](https://www.kaggle.com/datasets/) 放入 `data/raw/`
2. 运行数据预处理：

```bash
cd src
python data_process.py
```

将自动完成 URL 标准化（小写化、去协议前缀、去重）并按 70/20/10 比例划分训练/验证/测试集。

### 模型训练

```bash
cd src
python train.py
```

训练配置：
- `batch_size=256`，`max_length=128`
- `epochs=10`，学习率 `5e-5`（AdamW + 线性调度器，10% 预热）
- 验证集上选择最佳模型，保存至 `models/distilbert_tiny/phish_detector.pth`

### 模型评估

```bash
cd src
python evaluate.py
```

输出指标（准确率、精确率、召回率、F1、AUC-ROC）并生成 `models/roc_curve.png`。

### 导出 ONNX

```bash
cd src
python export_onnx.py
```

将 PyTorch 权重转换为 ONNX 格式，并验证 ONNX 推理结果与原始模型的一致性。

### 启动 Flask API

```bash
cd plugins/flask_api
python app.py
```

API 启动在 `http://localhost:5000`，提供以下端点：

- `POST /detect` — 检测单个 URL
  ```json
  {"url": "http://example.com"}
  ```
  返回：
  ```json
  {
    "success": true,
    "url": "http://example.com",
    "is_phishing": false,
    "phishing_score": 0.0215,
    "detection_time_ms": 12.3
  }
  ```

- `POST /detect_batch` — 批量检测
- `GET /health` — 健康检查

### 测试 API

```bash
cd plugins/flask_api
python test_api.py
```

## Chrome 扩展

### 安装

1. 打开 Chrome，进入 `chrome://extensions/`
2. 开启「开发者模式」
3. 点击「加载已解压的扩展程序」，选择 `plugins/chrome_ext/` 目录

### 功能

| 功能 | 说明 |
|------|------|
| **自动检测** | 页面加载时自动检测，弹出确认框警告 |
| **标签页徽章** | 危险 URL 显示红色 "危险"，合法 URL 显示绿色 "安全" |
| **地址栏集成** | 在地址栏输入 `phish` + 空格 + URL 进行即时检测 |
| **桌面通知** | 检测到钓鱼 URL 时发送系统通知 |
| **弹窗检测** | 点击扩展图标，手动输入 URL 进行检测 |

## 使用注意事项

- 模型推理需要先在本地启动 Flask API 服务（端口 5000）
- Chrome 扩展中的 `popup.js` 默认向 `http://localhost:5000/detect` 发送请求
- ONNX 模型文件约 255MB，确保磁盘空间充足
- 分类阈值 `PHISH_THRESHOLD = 0.3` 可根据实际应用场景调整（降低阈值可提高召回率，提高阈值可提高精确率）
