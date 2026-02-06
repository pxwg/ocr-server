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

app = FastAPI(title="Nougat OCR API (Offline Support)", version="1.2.1")

# --- 全局模型变量 ---
processor = None
model = None
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

dtype = torch.bfloat16 if device != "cpu" else torch.float32
model_lock = asyncio.Lock()  # 🔒 防止并发推理导致内存/显存崩溃


@app.on_event("startup")
async def startup_event():
    """启动时初始化模型：优先本地加载，若无则下载并持久化保存"""
    global processor, model

    print(f"🚀 正在初始化... (Device: {device}, Dtype: {dtype})")
    start_time = time.time()

    # 检查本地目录是否存在且不为空（简单判断是否有 config.json）
    is_local_available = os.path.exists(LOCAL_MODEL_PATH) and os.path.exists(
        os.path.join(LOCAL_MODEL_PATH, "config.json")
    )

    try:
        if is_local_available:
            print(f"📦 检测到本地权重，正在从 {LOCAL_MODEL_PATH} 离线加载...")
            # local_files_only=True 强制不联网检查
            processor = NougatProcessor.from_pretrained(
                LOCAL_MODEL_PATH, use_fast=False, local_files_only=True
            )
            model = VisionEncoderDecoderModel.from_pretrained(
                LOCAL_MODEL_PATH,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map=device,
                local_files_only=True,
            )
        else:
            print(f"🌐 本地未发现模型，正在从 HuggingFace 下载 {MODEL_TAG}...")
            # 第一次运行，联网下载
            processor = NougatProcessor.from_pretrained(MODEL_TAG, use_fast=False)
            model = VisionEncoderDecoderModel.from_pretrained(
                MODEL_TAG, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=device
            )

            # 下载完成后立即保存到本地，以便下次离线使用
            print(f"💾 正在将模型持久化保存至 {LOCAL_MODEL_PATH}...")
            os.makedirs(LOCAL_MODEL_PATH, exist_ok=True)
            model.save_pretrained(LOCAL_MODEL_PATH)
            processor.save_pretrained(LOCAL_MODEL_PATH)
            print("✅ 模型已本地化，下次启动将无需网络。")

        model.eval()
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

        print(f"✨ 加载完毕，总耗时: {time.time() - start_time:.2f}s")

    except Exception as e:
        print(f"❌ 加载失败: {e}")
        raise e


def process_image_sync(image: Image.Image) -> str:
    """同步推理逻辑"""
    if image.mode != "RGB":
        image = image.convert("RGB")

    pixel_values = processor(
        image, return_tensors="pt", do_crop_margin=False, do_thumbnail=True
    ).pixel_values.to(device, dtype=dtype)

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

    text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
    # 处理 LaTeX 格式
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text)
    text = re.sub(r"\\\[(.+?)\\\]", r"$$\n\1\n$$", text)
    return text


def convert_to_typst(markdown_text: str) -> str:
    """Pandoc 转换"""
    try:
        return pypandoc.convert_text(markdown_text, "typst", format="markdown")
    except RuntimeError as exc:
        raise RuntimeError(f"Pandoc 转换失败，请检查系统是否安装了 pandoc: {exc}")


# --- OpenAI 兼容协议数据模型 ---
class Message(BaseModel):
    role: str
    content: Union[str, List[dict]]


class ChatCompletionRequest(BaseModel):
    model: str = "nougat-base"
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
            raise HTTPException(status_code=400, detail="未在请求中找到 base64 图片")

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
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        start_time = time.time()
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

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
    return {
        "status": "ready",
        "model": MODEL_TAG,
        "model_loaded": model is not None,
        "offline_mode": os.path.exists(LOCAL_MODEL_PATH),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
