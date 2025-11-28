import requests

url = "http://127.0.0.1:5000/detect"
data = {"url": "alipay-upgrade2025.com"}
headers = {"Content-Type": "application/json"}

try:
    response = requests.post(url, json=data, headers=headers)
    print(f"响应状态码：{response.status_code}")
    print(f"响应内容：{response.json()}")
except Exception as e:
    print(f"测试失败：{e}")