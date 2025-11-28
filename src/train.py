import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AdamW, get_scheduler
from tqdm import tqdm
from model import LightweightPhishDetector

# 自定义数据集类
class PhishDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length=128):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        url = self.df.iloc[idx]["url"]
        label = self.df.iloc[idx]["label"]
        # 编码URL
        inputs = self.tokenizer(
            url,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        # 去除batch维度
        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long)
        }

# 训练函数
def train_model():
    # 1. 配置参数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 256
    epochs = 10
    learning_rate = 5e-5
    max_length = 128
    model_save_path = "D:\code\phishing-detection\models\distilbert_tiny/phish_detector.pth"

    # 2. 加载模型和tokenizer
    model = LightweightPhishDetector().to(device)
    tokenizer = model.tokenizer

    # 3. 加载数据集
    train_dataset = PhishDataset("D:/code/phishing-detection/data/processed/train.csv", tokenizer, max_length)
    val_dataset = PhishDataset("D:/code/phishing-detection/data/processed/val.csv", tokenizer, max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 4. 优化器和学习率调度器
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    num_training_steps = epochs * len(train_loader)
    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=int(num_training_steps * 0.1),  # 预热10%
        num_training_steps=num_training_steps
    )

    # 5. 损失函数
    loss_fn = nn.CrossEntropyLoss()

    # 6. 训练循环
    best_val_acc = 0.0
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch in train_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            # 前向传播
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(logits, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            # 统计
            train_loss += loss.item()
            preds = torch.softmax(logits, dim=1).argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

            # 更新进度条
            train_bar.set_postfix(
                loss=train_loss/train_total,
                acc=train_correct/train_total
            )

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
        with torch.no_grad():
            for batch in val_bar:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)

                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(logits, labels)

                val_loss += loss.item()
                preds = torch.softmax(logits, dim=1).argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

                val_bar.set_postfix(
                    loss=val_loss/val_total,
                    acc=val_correct/val_total
                )

        # 计算验证集指标
        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1} → 训练损失：{train_loss/train_total:.4f}，训练准确率：{train_correct/train_total:.4f}")
        print(f"Epoch {epoch+1} → 验证损失：{val_loss/val_total:.4f}，验证准确率：{val_acc:.4f}")

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"保存最优模型，验证准确率：{best_val_acc:.4f}")

    print(f"训练完成！最优验证准确率：{best_val_acc:.4f}，模型保存至：{model_save_path}")

if __name__ == "__main__":
    train_model()