import os
import pandas as pd
import re
from tqdm import tqdm
from sklearn.model_selection import train_test_split


# 补充URL标准化函数
def normalize_url(url):
    """标准化URL：去除多余字符、统一格式"""
    if pd.isna(url) or url == "":
        return ""
    # 去除URL首尾空格
    url = url.strip()
    # 统一为小写
    url = url.lower()
    # 去除http/https前缀（可选，根据需求调整）
    url = re.sub(r"^https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    # 去除末尾斜杠
    if url.endswith("/"):
        url = url[:-1]
    return url


# 加载并预处理数据集（适配唯一数据集）
def process_dataset():
    # 1. 加载数据集
    file_path = "D:/code/phishing-detection/data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"
    try:
        df = pd.read_csv(file_path)
        print(f"成功加载数据集，共 {len(df)} 条数据")
    except Exception as e:
        print(f"加载数据集失败：{e}")
        return

    # 2. 分析数据集列名（关键！先打印列名，确认标签列名称）
    print("数据集列名：", df.columns.tolist())

    # 3. 适配标签列（根据实际列名调整，以下是通用方案）
    # 假设标签列可能叫：is_phishing、label、phishing、status 等，先尝试常见名称
    label_col = None
    for col in df.columns:
        if col.lower() in ["is_phishing", "label", "phishing", "status"]:
            label_col = col
            break
    # 如果没找到，手动指定（你需要根据实际列名修改！）
    if label_col is None:

        label_col = "phishing"

    # 4. 数据清洗：只保留URL和标签列，统一标签为1（钓鱼）/0（合法）
    # 先确认URL列名称（同理，常见为url、URL、link等）
    url_col = "url" if "url" in df.columns else df.columns[0]  # 优先选url列，否则选第一列
    df = df[[url_col, label_col]].rename(columns={url_col: "url", label_col: "label"})

    # 统一标签：确保标签是1/0（处理可能的布尔值/字符串标签）
    df["label"] = df["label"].map(lambda x: 1 if x in [1, True, "1", "phishing", "yes"] else 0)

    # 5. 去重、标准化URL、过滤空值
    # 去重
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    # 标准化URL
    tqdm.pandas(desc="标准化URL")
    df["url"] = df["url"].progress_apply(normalize_url)
    # 过滤空URL
    df = df[df["url"] != ""].reset_index(drop=True)
    print(f"数据清洗完成，剩余 {len(df)} 条有效数据")

    # 6. 划分训练/验证/测试集（7:2:1）
    train_df, temp_df = train_test_split(
        df, test_size=0.3, random_state=42, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=1 / 3, random_state=42, stratify=temp_df["label"]
    )
    processed_dir = "D:\code\phishing-detection\data\processed"
    # 7. 保存预处理后的数据
    train_df.to_csv(f"{processed_dir}/train.csv", index=False)
    val_df.to_csv(f"{processed_dir}/val.csv", index=False)
    test_df.to_csv(f"{processed_dir}/test.csv", index=False)

    # 打印统计信息
    print("\n数据集预处理完成！")
    print(f"训练集：{len(train_df)}条，钓鱼样本占比：{train_df['label'].mean():.2%}")
    print(f"验证集：{len(val_df)}条，钓鱼样本占比：{val_df['label'].mean():.2%}")
    print(f"测试集：{len(test_df)}条，钓鱼样本占比：{test_df['label'].mean():.2%}")


# 执行预处理
if __name__ == "__main__":
    process_dataset()