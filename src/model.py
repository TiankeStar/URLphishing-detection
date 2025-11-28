import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertTokenizer

class LightweightPhishDetector(nn.Module):
    def __init__(self, pretrained_model_name="distilbert-base-uncased-finetuned-sst-2-english", num_labels=2):
        super().__init__()
        # 加载轻量级DistilBERT-tiny（若没有tiny版，用base版轻量化）
        self.distilbert = DistilBertModel.from_pretrained(pretrained_model_name)
        # 轻量化：冻结前1层参数，仅训练后1层
        for param in list(self.distilbert.parameters())[:len(list(self.distilbert.parameters()))//2]:
            param.requires_grad = False
        # 字符+词级双嵌入融合层
        self.char_embedding = nn.Embedding(256, 128)  # 字符嵌入（ASCII码范围）
        self.word_embedding = self.distilbert.embeddings.word_embeddings  # 复用DistilBERT词嵌入
        # 融合层
        self.fusion = nn.Linear(128 + 768, 256)  # 字符嵌入(128) + DistilBERT词嵌入(768) → 256维
        # 分类层
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(256, num_labels)
        # 初始化tokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained(pretrained_model_name)

    def encode_char(self, url):
        """字符级编码：将URL转为ASCII码序列"""
        char_ids = []
        for c in url:
            ascii_code = ord(c) if ord(c) < 256 else 0
            char_ids.append(ascii_code)
        # 补齐/截断至128字符
        if len(char_ids) < 128:
            char_ids += [0] * (128 - len(char_ids))
        else:
            char_ids = char_ids[:128]
        return torch.tensor(char_ids, dtype=torch.long)

    def forward(self, input_ids, attention_mask=None):
        # 1. DistilBERT词级特征提取
        bert_output = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        word_feature = bert_output.last_hidden_state[:, 0, :]  # [CLS] token (batch_size, 768)

        # 2. 字符级特征提取（批量处理）
        batch_char_features = []
        for i in range(input_ids.shape[0]):
            # 将input_ids转回URL字符串
            url = self.tokenizer.decode(input_ids[i], skip_special_tokens=True)
            char_ids = self.encode_char(url).to(input_ids.device)
            char_feat = self.char_embedding(char_ids).mean(dim=0)  # 字符嵌入均值 (128)
            batch_char_features.append(char_feat)
        char_feature = torch.stack(batch_char_features)  # (batch_size, 128)

        # 3. 特征融合
        fusion_feat = self.fusion(torch.cat([word_feature, char_feature], dim=1))  # (batch_size, 256)
        fusion_feat = self.dropout(fusion_feat)

        # 4. 分类
        logits = self.classifier(fusion_feat)  # (batch_size, 2)
        return logits

# 测试模型
if __name__ == "__main__":
    model = LightweightPhishDetector()
    tokenizer = model.tokenizer
    # 测试输入
    test_url = "alipay-upgrade2025.com"
    inputs = tokenizer(test_url, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    pred = torch.softmax(logits, dim=1).argmax(dim=1).item()
    print(f"URL: {test_url} → 预测结果：{'钓鱼' if pred==1 else '合法'}")