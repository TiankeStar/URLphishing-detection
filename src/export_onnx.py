import os
# 配置Hugging Face国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_OFFLINE"] = "0"  # 关闭离线模式（确保走镜像）
import torch
from model import LightweightPhishDetector

def export_onnx():
    # 加载模型
    device = torch.device("cpu")  # ONNX导出建议用CPU
    model = LightweightPhishDetector().to(device)
    model.load_state_dict(torch.load("D:/code/phishing-detection/models/distilbert_tiny/phish_detector.pth", map_location=device))
    model.eval()

    # 构造示例输入
    tokenizer = model.tokenizer
    dummy_url = "test-phishing-url.com"
    dummy_input = tokenizer(
        dummy_url,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    # 导出ONNX
    onnx_save_path = "D:/code/phishing-detection/models/onnx/phish_detector.onnx"
    torch.onnx.export(
        model,
        (dummy_input["input_ids"], dummy_input["attention_mask"]),
        onnx_save_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        opset_version=18,
        do_constant_folding = True,  # 优化推理速度
        dynamo = False,  # 关键3：禁用新版动态导出引擎，避免opset23兼容问题
        export_params = True,  # 嵌入权重到ONNX文件
        verbose = False  # 关闭冗余日志
    )

    print(f"ONNX模型导出完成！保存至：{onnx_save_path}")

    # 验证ONNX模型
    import onnxruntime as ort
    ort_session = ort.InferenceSession(onnx_save_path)
    # 转换输入格式
    input_ids_np = dummy_input["input_ids"].cpu().numpy()
    attention_mask_np = dummy_input["attention_mask"].cpu().numpy()
    # 推理
    ort_outputs = ort_session.run(
        None,
        {"input_ids": input_ids_np, "attention_mask": attention_mask_np}
    )
    logits = torch.tensor(ort_outputs[0])
    pred = torch.softmax(logits, dim=1).argmax(dim=1).item()
    print(f"ONNX模型验证 → URL: {dummy_url} → 预测结果：{'钓鱼' if pred==1 else '合法'}")

if __name__ == "__main__":
    export_onnx()