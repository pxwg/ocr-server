"""
Nougat OCR API 调用示例
支持两种调用方式：
1. OpenAI 兼容格式 (/v1/chat/completions)
2. 简单文件上传格式 (/v1/ocr)
"""

import requests
import base64
from pathlib import Path


# 配置
API_BASE_URL = "http://localhost:8000"
IMAGE_PATH = "/Users/pxwg-dogggie/temp.png"


def example_openai_format():
    """示例 1: 使用 OpenAI 兼容格式调用"""
    print("=" * 50)
    print("示例 1: OpenAI 兼容格式")
    print("=" * 50)
    
    # 读取图片并转换为 base64
    with open(IMAGE_PATH, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    
    # 构造 OpenAI 格式的请求
    payload = {
        "model": "nougat-base",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "请识别这张图片中的文字和公式"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 3584
    }
    
    # 发送请求
    response = requests.post(
        f"{API_BASE_URL}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"}
    )
    
    if response.status_code == 200:
        result = response.json()
        print("\n✅ 识别成功!")
        print(f"模型: {result['model']}")
        print(f"推理时间: {result['usage']['inference_time']}")
        print("\n识别结果:")
        print("-" * 50)
        print(result['choices'][0]['message']['content'])
        print("-" * 50)
    else:
        print(f"❌ 请求失败: {response.status_code}")
        print(response.text)


def example_simple_upload():
    """示例 2: 使用简单的文件上传接口"""
    print("\n" + "=" * 50)
    print("示例 2: 简单文件上传格式")
    print("=" * 50)
    
    # 直接上传图片文件
    with open(IMAGE_PATH, "rb") as f:
        files = {"file": (Path(IMAGE_PATH).name, f, "image/png")}
        data = {"max_length": 3584}
        
        response = requests.post(
            f"{API_BASE_URL}/v1/ocr",
            files=files,
            data=data
        )
    
    if response.status_code == 200:
        result = response.json()
        print("\n✅ 识别成功!")
        print(f"推理时间: {result['inference_time']}")
        print("\n识别结果:")
        print("-" * 50)
        print(result['text'])
        print("-" * 50)
    else:
        print(f"❌ 请求失败: {response.status_code}")
        print(response.text)


def check_health():
    """检查服务健康状态"""
    print("\n" + "=" * 50)
    print("检查服务状态")
    print("=" * 50)
    
    response = requests.get(f"{API_BASE_URL}/health")
    if response.status_code == 200:
        result = response.json()
        print(f"✅ 服务状态: {result['status']}")
        print(f"✅ 模型已加载: {result['model_loaded']}")
    else:
        print(f"❌ 服务不可用")


if __name__ == "__main__":
    # 首先检查服务状态
    check_health()
    
    # 方式 1: OpenAI 兼容格式
    example_openai_format()
    
    # 方式 2: 简单上传
    example_simple_upload()
