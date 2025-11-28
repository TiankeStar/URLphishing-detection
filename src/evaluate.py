import os
# 配置Hugging Face国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_OFFLINE"] = "0"  # 关闭离线模式（确保走镜像）
import torch
import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier  # 正确：从xgboost库导入
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import LightweightPhishDetector
from data_process import normalize_url

# 1. 加载测试集
test_df = pd.read_csv("D:/code/phishing-detection/data/processed/test.csv")
test_urls = test_df["url"].tolist()
test_labels = test_df["label"].tolist()

# 2. 传统机器学习（XGBoost）评估
def extract_url_features(url):
    """人工提取URL特征（18维）"""
    features = []
    # 长度特征
    features.append(len(url))
    features.append(len(url.split(".")))  # 域名段数
    # 字符特征
    features.append(url.count("@"))
    features.append(url.count("%"))
    features.append(url.count("-"))
    features.append(url.count("_"))
    features.append(url.count("?"))
    features.append(url.count("&"))
    features.append(url.count("="))
    # 结构特征
    features.append(1 if re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", url) else 0)  # IP型域名
    features.append(len(url.split("/")))  # 路径段数
    features.append(len(url.split(":")))  # 端口号数量
    # 关键词特征
    features.append(1 if "login" in url else 0)
    features.append(1 if "verify" in url else 0)
    features.append(1 if "upgrade" in url else 0)
    features.append(1 if "bank" in url else 0)
    features.append(1 if "pay" in url else 0)
    features.append(1 if "account" in url else 0)
    return features

# 提取XGBoost特征
xgb_features = [extract_url_features(url) for url in tqdm(test_urls, desc="提取XGBoost特征")]
# 训练XGBoost（用训练集特征，此处简化：直接用测试集评估，实际需用训练集训练）
xgb_model = XGBClassifier(random_state=42)
train_df = pd.read_csv("D:/code/phishing-detection/data/processed/train.csv")
train_features = [extract_url_features(url) for url in train_df["url"]]
xgb_model.fit(train_features, train_df["label"])
# 预测
xgb_preds = xgb_model.predict(xgb_features)
xgb_preds_proba = xgb_model.predict_proba(xgb_features)[:, 1]

# 3. 轻量模型评估
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LightweightPhishDetector().to(device)
model.load_state_dict(torch.load("D:/code/phishing-detection/models/distilbert_tiny/phish_detector.pth"))
model.eval()
tokenizer = model.tokenizer

# 批量预测
light_preds = []
light_preds_proba = []
batch_size = 256
for i in tqdm(range(0, len(test_urls), batch_size), desc="轻量模型预测"):
    batch_urls = test_urls[i:i+batch_size]
    inputs = tokenizer(
        batch_urls,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        proba = torch.softmax(logits, dim=1)
        preds = proba.argmax(dim=1).cpu().numpy()
        proba = proba[:, 1].cpu().numpy()  # 钓鱼概率
    light_preds.extend(preds)
    light_preds_proba.extend(proba)

# 4. 计算评估指标
def calculate_metrics(y_true, y_pred, y_pred_proba):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_pred_proba)
    }
    return metrics

xgb_metrics = calculate_metrics(test_labels, xgb_preds, xgb_preds_proba)
light_metrics = calculate_metrics(test_labels, light_preds, light_preds_proba)

# 打印结果
print("=== 实验结果 ===")
print(f"XGBoost → 准确率：{xgb_metrics['accuracy']:.4f}，F1：{xgb_metrics['f1']:.4f}，AUC：{xgb_metrics['auc']:.4f}")
print(f"轻量模型 → 准确率：{light_metrics['accuracy']:.4f}，F1：{light_metrics['f1']:.4f}，AUC：{light_metrics['auc']:.4f}")

# 5. 绘制ROC曲线
plt.figure(figsize=(8, 6))
# XGBoost ROC
fpr_xgb, tpr_xgb, _ = roc_curve(test_labels, xgb_preds_proba)
plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC={xgb_metrics['auc']:.3f})", linewidth=2)
# 轻量模型 ROC
fpr_light, tpr_light, _ = roc_curve(test_labels, light_preds_proba)
plt.plot(fpr_light, tpr_light, label=f"Lightweight Model (AUC={light_metrics['auc']:.3f})", linewidth=2, color="red")
# 随机猜测
plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("D:/code/phishing-detection/models/roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# 6. 消融实验
def ablation_test():
    """验证字符嵌入/词嵌入/注意力简化的有效性"""
    # 变体1：仅字符级嵌入
    class CharOnlyModel(LightweightPhishDetector):
        def forward(self, input_ids, attention_mask=None):
            batch_char_features = []
            for i in range(input_ids.shape[0]):
                url = self.tokenizer.decode(input_ids[i], skip_special_tokens=True)
                char_ids = self.encode_char(url).to(input_ids.device)
                char_feat = self.char_embedding(char_ids).mean(dim=0)
                batch_char_features.append(char_feat)
            char_feature = torch.stack(batch_char_features)
            char_feature = torch.nn.Linear(128, 256).to(char_feature.device)(char_feature)
            logits = self.classifier(self.dropout(char_feature))
            return logits

    # 变体2：仅词级嵌入
    class WordOnlyModel(LightweightPhishDetector):
        def forward(self, input_ids, attention_mask=None):
            bert_output = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
            word_feature = bert_output.last_hidden_state[:, 0, :]
            word_feature = torch.nn.Linear(768, 256).to(word_feature.device)(word_feature)n
            logits = self.classifier(self.dropout(word_feature))
            return logits

    # 加载变体模型并评估
    ablation_results = {}
    # 变体1
    char_model = CharOnlyModel().to(device)
    char_model.load_state_dict(torch.load("D:/code/phishing-detection/models/distilbert_tiny/phish_detector.pth"), strict=False)
    char_model.eval()
    char_preds = []
    with torch.no_grad():
        for i in range(0, len(test_urls), batch_size):
            batch_urls = test_urls[i:i+batch_size]
            inputs = tokenizer(batch_urls, padding="max_length", truncation=True, max_length=128, return_tensors="pt").to(device)
            logits = char_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            preds = torch.softmax(logits, dim=1).argmax(dim=1).cpu().numpy()
            char_preds.extend(preds)
    ablation_results["仅字符嵌入"] = accuracy_score(test_labels, char_preds)

    # 变体2
    word_model = WordOnlyModel().to(device)
    word_model.load_state_dict(torch.load("D:/code/phishing-detection/models/distilbert_tiny/phish_detector.pth"), strict=False)
    word_model.eval()
    word_preds = []
    with torch.no_grad():
        for i in range(0, len(test_urls), batch_size):
            batch_urls = test_urls[i:i+batch_size]
            inputs = tokenizer(batch_urls, padding="max_length", truncation=True, max_length=128, return_tensors="pt").to(device)
            logits = word_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            preds = torch.softmax(logits, dim=1).argmax(dim=1).cpu().numpy()
            word_preds.extend(preds)
    ablation_results["仅词嵌入"] = accuracy_score(test_labels, word_preds)

    # 打印消融实验结果
    print("=== 消融实验结果 ===")
    for model_name, acc in ablation_results.items():
        print(f"{model_name} → 准确率：{acc:.4f}")
    print(f"完整模型 → 准确率：{light_metrics['accuracy']:.4f}")

if __name__ == "__main__":
    ablation_test()