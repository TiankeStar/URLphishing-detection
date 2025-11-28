conda activate ldk

python app.py  
# 例如 python phishing_detect.py
运行说明
数据集准备：
下载公开数据集（PhishTank、Kaggle 2024 Phishing URL、Chinese Phish Dataset），放入data/raw目录；
运行src/data_process.py完成预处理。
模型训练：
运行src/train.py，训练完成后模型保存至models/distilbert_tiny/。
实验评估：
运行src/evaluate.py，生成 ROC 曲线和消融实验结果。
ONNX 导出：
运行src/export_onnx.py，导出轻量模型至models/onnx/。
浏览器插件部署：
启动后端服务：运行plugins/flask_api/app.py；
Chrome 浏览器打开chrome://extensions/，开启 “开发者模式”，加载已解压的扩展程序（选择plugins/chrome_ext/目录）；
打开插件弹窗，输入 URL 即可检测。
5. 注意事项
若没有 DistilBERT-tiny 预训练模型，可使用distilbert-base-uncased替代，并通过冻结层实现轻量化；
数据集列名需与代码匹配，若数据集格式不同，需调整data_process.py中的列名映射；
浏览器插件需后端服务（flask_api）运行在本地 5000 端口，确保无端口占用；