// 绑定检测按钮点击事件
document.getElementById("detect-btn").addEventListener("click", async () => {
  const urlInput = document.getElementById("url-input");
  const resultDiv = document.getElementById("result");
  const url = urlInput.value.trim();

  // 空值校验
  if (!url) {
    resultDiv.className = "result error";
    resultDiv.innerHTML = " 请输入有效的URL！";
    resultDiv.style.display = "block";
    return;
  }

  try {
    // 调用本地Flask API
    const response = await fetch("http://127.0.0.1:5000/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: url })
    });

    const res = await response.json();
    if (res.code === 200) {
      // 检测成功
      const isPhish = res.data.is_phishing;
      const confidence = res.data.confidence;
      resultDiv.className = `result ${isPhish ? "phish" : "safe"}`;
      resultDiv.innerHTML = `
        ${isPhish ? "钓鱼网站" : "合法网站"}<br>
        URL：${url}<br>
        置信度：${(confidence * 100).toFixed(2)}%
      `;
    } else {
      // API返回错误
      resultDiv.className = "result error";
      resultDiv.innerHTML = ` ${res.message}`;
    }
  } catch (error) {
    // API连接失败（如服务未启动）
    resultDiv.className = "result error";
    resultDiv.innerHTML = ` 检测失败！<br>请检查：<br>1. 后端服务是否启动（app.py）<br>2. 端口是否为5000<br>3. 防火墙是否放行`;
    console.error("API调用失败：", error);
  }

  // 显示结果
  resultDiv.style.display = "block";
});