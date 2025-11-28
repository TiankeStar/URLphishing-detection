import os
# 配置Hugging Face国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_OFFLINE"] = "0"  # 关闭离线模式（确保走镜像）
from flask import Flask, request, jsonify
import onnxruntime as ort
import torch
import numpy as np
from transformers import DistilBertTokenizer
import traceback
from urllib.parse import urlparse  # 解析域名提取特征
app = Flask(__name__)

# 加载ONNX模型和tokenizer
try:
   ort_session = ort.InferenceSession("D:/code/phishing-detection/models/onnx/phish_detector.onnx")
   tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
   max_length = 128
   PHISH_THRESHOLD = 0.3  # 降低判定阈值（从0.5→0.3，更敏感）
   print("模型和Tokenizer加载成功！")
except Exception as e:
    print(f"模型加载失败：{e}")
    traceback.print_exc()


# 新增：URL特征增强函数（突出钓鱼特征）
def enhance_phish_features(url: str) -> str:
    """增强URL的钓鱼特征，帮助模型识别"""
    # 1. 解析域名（去掉http/https/路径，聚焦核心域名）
    parsed = urlparse(url)
    domain = parsed.netloc or url  # 无协议时直接用原URL
    # 2. 标记钓鱼诱导关键词
    phish_keywords = ["upgrade", "login", "verify", "bank", "alipay", "wechat",
                      "password", "account", "secure", "auth", "payment"]
    for kw in phish_keywords:
        if kw in domain.lower():
            domain = f"[PHISH_KEYWORD:{kw}] " + domain  # 前置标记，强化特征
    # 3. 标记异常域名（含数字的仿冒域名，如bilibili1.com）
    main_domain = domain.split(".")[-2] if "." in domain else domain
    if any(c.isdigit() for c in main_domain):
        domain = f"[FAKE_DOMAIN] " + domain
    # 4. 标记非标准端口（如:8080/:3389）
    if ":" in domain and domain.split(":")[-1].isdigit():
        domain = f"[ABNORMAL_PORT] " + domain
    return domain

@app.route("/detect", methods=["POST"])
def detect_phishing():
    try:
        # 获取请求参数
        data = request.get_json()
        print(f"收到请求数据：{data}")  # 打印请求数据
        url = data.get("url", "")
        if not url:
            return jsonify({"error": "URL不能为空"}), 400

        # 预处理URL
        url_lower = url.lower()
        # 新增：补全协议（避免无http/https的URL分词异常）
        if not url_lower.startswith(("http://", "https://")):
            url_lower = "https://" + url_lower
        # 截断过长URL
        if len(url_lower) > max_length:
            url_lower = url_lower[:max_length]

        # 编码URL
        inputs = tokenizer(
            url,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="np"
        )
        input_ids = inputs["input_ids"].astype(np.int64)
        attention_mask = inputs["attention_mask"].astype(np.int64)

        # ONNX推理
        outputs = ort_session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})
        logits = torch.tensor(outputs[0])
        proba = torch.softmax(logits, dim=1).cpu().numpy()[0]

        # 打印原始概率（关键调试！看钓鱼概率是否真的低）
        print(f"URL: {url} → 合法概率：{proba[0]:.4f}，钓鱼概率：{proba[1]:.4f}")

        pred_label = 1 if proba[1] > PHISH_THRESHOLD else 0
        pred_proba = float(proba[1])

        # 返回结果
        return jsonify({
            "url": url,
            "is_phishing": bool(pred_label),
            "phishing_probability": pred_proba,
            "message": "钓鱼网站" if pred_label else "合法网站"
        })
    except Exception as e:
        print(f"处理请求时出错：{e}")
        traceback.print_exc()
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500

# 处理根路径和favicon.ico的404
@app.route("/", methods=["GET"])
def index():
    return jsonify({"message": "钓鱼网站检测API", "usage": "POST /detect with {url: 'xxx'}"})

@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return "", 204  # 空响应，避免404

if __name__ == "__main__":
    # 启动服务，允许跨域（适配Chrome插件）
    from flask_cors import CORS
    CORS(app)
    app.run(host="0.0.0.0", port=5000, debug=True)