// 配置：钓鱼概率阈值（和后端一致）
const PHISH_THRESHOLD = 0.3;

// 1. 监听标签页URL变化（用户点击链接/输入地址栏后导航）
chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  // 仅当页面开始加载/URL变化时触发（避免重复检测）
  if ((changeInfo.status === "loading" || changeInfo.url) && tab.url && !tab.url.startsWith("chrome://")) {
    await detectAndWarn(tabId, tab.url);
  }
});

// 2. 监听地址栏输入（用户输入URL后按回车前，可选）
chrome.omnibox.onInputEntered.addListener(async (url) => {
  // 补全协议（如用户输入"alipay-upgrade2025.com"）
  const fullUrl = url.startsWith("http") ? url : `https://${url}`;
  // 检测并警告
  await detectAndWarn(null, fullUrl);
  // 导航到URL（若用户确认）
  chrome.tabs.update({ url: fullUrl });
});

// 核心函数：检测URL并弹窗警告
async function detectAndWarn(tabId, url) {
  try {
    // 调用Flask API检测
    const response = await fetch("http://127.0.0.1:5000/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: url })
    });

    const result = await response.json();
    if (result.phishing_probability > PHISH_THRESHOLD) {
      // 3. 弹出浏览器警告框（核心！拦截钓鱼URL）
      const warnMessage = `⚠️ 检测到钓鱼URL！\nURL：${url}\n钓鱼概率：${(result.phishing_probability * 100).toFixed(2)}%`;

      // 方式1：标签页内弹出警告（阻断导航，最强提醒）
      if (tabId) {
        chrome.scripting.executeScript({
          target: { tabId: tabId },
          func: (message) => {
            // 弹窗警告，用户确认后才继续加载页面
            const confirm = window.confirm(message + "\n\n是否继续访问？");
            if (!confirm) {
              window.stop(); // 停止页面加载
              window.location.href = "about:blank"; // 跳转到空白页
            }
          },
          args: [warnMessage]
        });
      }

      // 方式2：桌面通知（辅助提醒，可选）
      chrome.notifications.create({
        type: "basic",
        iconUrl: "D:/code/phishing-detection/plugins/chrome_ext/icons/icon48.png",
        title: "钓鱼URL警告",
        message: warnMessage
      });

      // 更新插件图标badge（红色+危险）
      if (tabId) {
        chrome.action.setBadgeText({ tabId: tabId, text: "危险" });
        chrome.action.setBadgeBackgroundColor({ tabId: tabId, color: "#ff0000" });
      }
    } else {
      // 合法URL：绿色+安全
      if (tabId) {
        chrome.action.setBadgeText({ tabId: tabId, text: "安全" });
        chrome.action.setBadgeBackgroundColor({ tabId: tabId, color: "#00ff00" });
      }
    }
  } catch (error) {
    // API调用失败（如后端未启动）
    console.error("检测失败：", error);
    if (tabId) {
      chrome.action.setBadgeText({ tabId: tabId, text: "未检测" });
      chrome.action.setBadgeBackgroundColor({ tabId: tabId, color: "#cccccc" });
    }
  }
}