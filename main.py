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
import asyncio
import gc
import pypandoc

# --- 配置部分 ---
MODEL_TAG = "facebook/nougat-base"
LOCAL_MODEL_PATH = "./nougat_weights"
HOST = "0.0.0.0"
PORT = 8000
MAX_LENGTH = 3584

app = FastAPI(title="Nougat OCR API (Stable)", version="1.2.0")

# --- 全局模型变量 ---
processor = None
model = None
device = "mps"
dtype = torch.bfloat16
model_lock = asyncio.Lock()  # 🔒 防止并发推理导致显存爆炸


@app.on_event("startup")
async def startup_event():
    """启动时一次性加载模型，利用系统内存压缩机制"""
    global processor, model
    
    print(f"🚀 正在初始化... (Device: {device})")
    start_time = time.time()
    
    # 路径判断
    model_path = (
        LOCAL_MODEL_PATH
        if os.path.exists(LOCAL_MODEL_PATH) and os.listdir(LOCAL_MODEL_PATH)
        else MODEL_TAG
    )
    
    try:
        processor = NougatProcessor.from_pretrained(model_path, use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map=device,
        )
        model.eval()
        
        # 🌟 首次加载后强制整理一次内存，减少碎片
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
            
        print(f"✅ 模型加载完毕 ({MODEL_TAG})，耗时: {time.time() - start_time:.2f}s")
        print("💡 提示：闲置时 macOS 会自动压缩内存占用，无需手动释放。")
        
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        raise e


def process_image_sync(image: Image.Image) -> str:
    """同步推理逻辑，将被放入线程池执行"""
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # 预处理
    pixel_values = processor(
        image, return_tensors="pt", do_crop_margin=False, do_thumbnail=True
    ).pixel_values.to(device, dtype=dtype)
    
    # 推理
    with torch.inference_mode():
        outputs = model.generate(
            pixel_values,
            min_length=1,
            max_length=MAX_LENGTH,
            bad_words_ids=[[processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
            output_scores=True,
            num_beams=1,
            use_cache=True,
        )

    # 解码
    text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
    
    # 后处理
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text)
    text = re.sub(r"\\\[(.+?)\\\]", r"$$\n\1\n$$", text)
    
    return text


def convert_to_typst(markdown_text: str) -> str:
    """使用 pandoc 将 Markdown 转换为 Typst"""
    try:
        return pypandoc.convert_text(markdown_text, "typst", format="markdown")
    except RuntimeError as exc:
        raise RuntimeError(f"Pandoc conversion failed: {exc}") from exc


# --- 数据模型保持不变 ---
class Message(BaseModel):
    role: str
    content: Union[str, List[dict]]


class ChatCompletionRequest(BaseModel):
    model: str = "nougat-small"  # 更新默认值
    messages: List[Message]
    max_tokens: Optional[int] = MAX_LENGTH
    temperature: Optional[float] = 0.0
    stream: Optional[bool] = False


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]
    usage: dict


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    try:
        start_time = time.time()

        # 提取图片
        image = None
        for message in request.messages:
            if isinstance(message.content, list):
                for content_part in message.content:
                    if (
                        isinstance(content_part, dict)
                        and content_part.get("type") == "image_url"
                    ):
                        url = content_part.get("image_url", {}).get("url", "")
                        if url.startswith("data:image"):
                            base64_data = url.split(",")[1]
                            image = Image.open(
                                io.BytesIO(base64.b64decode(base64_data))
                            )
                        break
            if image:
                break

        if not image:
            raise HTTPException(status_code=400, detail="未找到图片")

        # 🔒 加锁执行推理，防止并发
        async with model_lock:
            result_text = await asyncio.to_thread(process_image_sync, image)

        inference_time = time.time() - start_time

        return ChatCompletionResponse(
            id=f"chatcmpl-{int(time.time() * 1000)}",
            created=int(time.time()),
            model=request.model,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result_text},
                    "finish_reason": "stop",
                }
            ],
            usage={
                "prompt_tokens": 0,
                "completion_tokens": len(result_text),
                "total_tokens": len(result_text),
                "inference_time": f"{inference_time:.2f}s",
            },
        )
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        start_time = time.time()
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # 🔒 加锁执行推理
        async with model_lock:
            result_text = await asyncio.to_thread(process_image_sync, image)

        return JSONResponse(
            content={
                "success": True,
                "text": result_text,
                "inference_time": f"{time.time() - start_time:.2f}s",
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/ocr/typst")
async def ocr_typst_endpoint(file: UploadFile = File(...)):
    try:
        start_time = time.time()
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # 🔒 加锁执行推理
        async with model_lock:
            markdown_text = await asyncio.to_thread(process_image_sync, image)
        
        typst_text = convert_to_typst(markdown_text)

        return JSONResponse(
            content={
                "success": True,
                "text": typst_text,
                "format": "typst",
                "inference_time": f"{time.time() - start_time:.2f}s",
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    return {"status": "ready", "model": MODEL_TAG, "model_loaded": model is not None}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
