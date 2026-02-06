from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Union
from PIL import Image
from transformers import NougatProcessor, VisionEncoderDecoderModel
import torch
import re
import time
import os
import base64
import io
import uvicorn
from datetime import datetime

# --- 配置部分 ---
MODEL_TAG = "facebook/nougat-base"
LOCAL_MODEL_PATH = "./nougat_weights"
HOST = "0.0.0.0"
PORT = 8000

app = FastAPI(title="Nougat OCR API", version="1.0.0")

# 全局模型变量
processor = None
model = None
dtype = None


# --- OpenAI 兼容的数据模型 ---
class Message(BaseModel):
    role: str
    content: Union[str, List[dict]]


class ChatCompletionRequest(BaseModel):
    model: str = "nougat-base"
    messages: List[Message]
    max_tokens: Optional[int] = 3584
    temperature: Optional[float] = 0.0
    stream: Optional[bool] = False


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]
    usage: dict


@app.on_event("startup")
async def load_model():
    """服务启动时加载模型"""
    global processor, model, dtype

    start_time = time.time()
    print(f"正在初始化... (Device: MPS, Dtype: bfloat16)")

    # 模型路径判断逻辑
    if os.path.exists(LOCAL_MODEL_PATH) and os.listdir(LOCAL_MODEL_PATH):
        print(f"✅ 检测到本地模型，正在从 {LOCAL_MODEL_PATH} 加载 (离线模式)...")
        model_name_or_path = LOCAL_MODEL_PATH
        need_save = False
    else:
        print(f"🌐 本地未找到模型，正在从 HuggingFace Hub 下载 {MODEL_TAG}...")
        model_name_or_path = MODEL_TAG
        need_save = True

    # 加载 Processor
    try:
        processor = NougatProcessor.from_pretrained(model_name_or_path, use_fast=False)
    except Exception as e:
        print(f"Processor 加载失败: {e}")
        raise

    # M3 芯片对 bfloat16 支持良好
    dtype = torch.bfloat16

    # 加载 Model
    model = VisionEncoderDecoderModel.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="mps",
    )

    # 如果是首次下载，则保存到本地
    if need_save:
        print(f"💾 正在将模型保存到 {LOCAL_MODEL_PATH} 以便下次离线使用...")
        processor.save_pretrained(LOCAL_MODEL_PATH)
        model.save_pretrained(LOCAL_MODEL_PATH)
        print("✅ 模型保存完成！")

    model.eval()
    print(f"✅ 模型加载完成，耗时: {time.time() - start_time:.2f}s")
    print(f"🚀 服务器运行在 http://{HOST}:{PORT}")


def process_image(image: Image.Image, max_length: int = 3584) -> str:
    """处理图片并返回 OCR 结果"""
    if image.mode != "RGB":
        image = image.convert("RGB")

    # 预处理
    pixel_values = processor(
        image, return_tensors="pt", do_crop_margin=False, do_thumbnail=True
    ).pixel_values.to("mps", dtype=dtype)

    # 推理
    with torch.inference_mode():
        outputs = model.generate(
            pixel_values,
            min_length=1,
            max_length=max_length,
            bad_words_ids=[[processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
            output_scores=True,
            num_beams=1,
            use_cache=True,
        )

    # 解码
    generated_text = processor.batch_decode(
        outputs.sequences, skip_special_tokens=True
    )[0]

    # 后处理 LaTeX 格式
    generated_text = re.sub(r"\\\((.+?)\\\)", r"$\1$", generated_text)
    generated_text = re.sub(r"\\\[(.+?)\\\]", r"$$\n\1\n$$", generated_text)

    return generated_text


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI 兼容的聊天完成接口"""
    try:
        start_time = time.time()

        # 从消息中提取图片
        image = None
        for message in request.messages:
            if isinstance(message.content, list):
                for content_part in message.content:
                    if isinstance(content_part, dict):
                        if content_part.get("type") == "image_url":
                            image_url = content_part.get("image_url", {})
                            url = image_url.get("url", "")

                            # 处理 base64 编码的图片
                            if url.startswith("data:image"):
                                base64_data = url.split(",")[1]
                                image_data = base64.b64decode(base64_data)
                                image = Image.open(io.BytesIO(image_data))
                            elif url.startswith("http"):
                                raise HTTPException(
                                    status_code=400, detail="暂不支持 HTTP URL"
                                )
                            break
            if image:
                break

        if not image:
            raise HTTPException(status_code=400, detail="请求中未找到图片")

        # 处理图片
        result_text = process_image(image, max_length=request.max_tokens)

        inference_time = time.time() - start_time

        # 构造 OpenAI 格式的响应
        response = ChatCompletionResponse(
            id=f"chatcmpl-{int(time.time() * 1000)}",
            created=int(time.time()),
            model=request.model,
            choices=[
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            usage={
                "prompt_tokens": 0,
                "completion_tokens": len(result_text.split()),
                "total_tokens": len(result_text.split()),
                "inference_time": f"{inference_time:.2f}s",
            },
        )

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/ocr")
async def ocr_endpoint(file: UploadFile = File(...), max_length: int = 3584):
    """简单的 OCR 接口，直接上传图片文件"""
    try:
        start_time = time.time()

        # 读取上传的图片
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # 处理图片
        result_text = process_image(image, max_length=max_length)

        inference_time = time.time() - start_time

        return JSONResponse(
            content={
                "success": True,
                "text": result_text,
                "inference_time": f"{inference_time:.2f}s",
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/")
async def root():
    """根路径信息"""
    return {
        "service": "Nougat OCR API",
        "version": "1.0.0",
        "endpoints": {
            "chat_completions": "/v1/chat/completions (POST)",
            "ocr": "/v1/ocr (POST)",
            "health": "/health (GET)",
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
