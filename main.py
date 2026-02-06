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
# 使用 small 版本以节省约 30% 显存
MODEL_TAG = "facebook/nougat-base"
# 建议改为 "facebook/nougat-small" 如果对精度要求不是极致
# MODEL_TAG = "facebook/nougat-small"

LOCAL_MODEL_PATH = "./nougat_weights"
HOST = "0.0.0.0"
PORT = 8000
IDLE_TIMEOUT = 300  # 闲置 300秒 (5分钟) 后自动卸载模型
MAX_LENGTH = 3584  # Nougat-small 的序列长度限制

app = FastAPI(title="Nougat OCR API (Optimized)", version="1.1.0")


# --- 显存管理核心类 ---
class ModelManager:
    def __init__(self):
        self.processor = None
        self.model = None
        self.dtype = torch.bfloat16
        self.device = "mps"  # 强制 MPS
        self.last_access_time = 0
        self.lock = asyncio.Lock()
        self.is_loading = False

        # 启动自动卸载监控任务
        asyncio.create_task(self.auto_unload_monitor())

    async def load_model(self):
        """按需加载模型"""
        if self.model is not None:
            self.last_access_time = time.time()
            return

        print(f"🔄 [内存优化] 收到请求，正在加载模型 ({MODEL_TAG})...")
        t0 = time.time()

        model_path = (
            LOCAL_MODEL_PATH
            if os.path.exists(LOCAL_MODEL_PATH) and os.listdir(LOCAL_MODEL_PATH)
            else MODEL_TAG
        )

        try:
            self.processor = NougatProcessor.from_pretrained(model_path, use_fast=False)
            self.model = VisionEncoderDecoderModel.from_pretrained(
                model_path,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                device_map=self.device,
            )
            self.model.eval()
            self.last_access_time = time.time()
            print(f"✅ 模型加载完成，耗时: {time.time() - t0:.2f}s")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise e

    def unload_model(self):
        """释放模型并清理显存"""
        if self.model is None:
            return

        print("♻️ [内存优化] 闲置超时，正在卸载模型以释放内存...")
        del self.model
        del self.processor
        self.model = None
        self.processor = None

        # 强制垃圾回收
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        print("✅ 内存清理完成，当前仅占用基础系统资源。")

    async def auto_unload_monitor(self):
        """后台监控任务"""
        while True:
            await asyncio.sleep(60)  # 每60秒检查一次
            async with self.lock:
                if self.model is not None and (
                    time.time() - self.last_access_time > IDLE_TIMEOUT
                ):
                    self.unload_model()

    async def process_image(self, image: Image.Image):
        """线程安全的推理入口"""
        async with self.lock:
            await self.load_model()

            if image.mode != "RGB":
                image = image.convert("RGB")

            # 预处理
            pixel_values = self.processor(
                image, return_tensors="pt", do_crop_margin=False, do_thumbnail=True
            ).pixel_values.to(self.device, dtype=self.dtype)

            # 推理
            with torch.inference_mode():
                outputs = self.model.generate(
                    pixel_values,
                    min_length=1,
                    max_length=MAX_LENGTH,
                    bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                    return_dict_in_generate=True,
                    output_scores=True,
                    num_beams=1,
                    use_cache=True,
                )

            generated_text = self.processor.batch_decode(
                outputs.sequences, skip_special_tokens=True
            )[0]

            # 更新访问时间，防止在推理后立即被卸载
            self.last_access_time = time.time()

            # 后处理
            generated_text = re.sub(r"\\\((.+?)\\\)", r"$\1$", generated_text)
            generated_text = re.sub(r"\\\[(.+?)\\\]", r"$$\n\1\n$$", generated_text)

            return generated_text

    def convert_to_typst(self, markdown_text: str) -> str:
        """使用 pandoc 将 Markdown 转换为 Typst"""
        try:
            return pypandoc.convert_text(markdown_text, "typst", format="markdown")
        except RuntimeError as exc:
            raise RuntimeError(f"Pandoc conversion failed: {exc}") from exc


# 全局管理器实例
model_manager = None


@app.on_event("startup")
async def startup_event():
    global model_manager
    model_manager = ModelManager()
    # 注意：启动时不加载模型，保持极低内存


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

        # 提取图片逻辑不变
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

        # 使用管理器进行推理
        result_text = await model_manager.process_image(image)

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

        result_text = await model_manager.process_image(image)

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

        markdown_text = await model_manager.process_image(image)
        typst_text = model_manager.convert_to_typst(markdown_text)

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
    # 返回当前模型是否已加载
    loaded = model_manager.model is not None if model_manager else False
    return {"status": "healthy", "model_loaded": loaded}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
