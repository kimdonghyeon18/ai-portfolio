"""알약 탐지 API 서버. 실행: uvicorn app:app --port 8080"""
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from model import PillModel

HERE = Path(__file__).parent
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = ("JPEG", "PNG", "WEBP")
lock = threading.Lock()  # 추론 하나가 CPU를 모두 쓰므로 한 번에 한 장씩 처리한다


@asynccontextmanager
async def lifespan(app):
    app.state.model = PillModel(
        os.environ.get("MODEL_DIR", HERE / "models"),
        det_conf=float(os.environ.get("DET_CONF", 0.25)),
        cls_conf=float(os.environ.get("CLS_CONF", 0.6)),
    )
    app.state.model.predict(np.zeros((960, 960, 3), np.uint8))  # 첫 요청이 느리지 않게 미리 한 번 실행
    yield


app = FastAPI(title="알약 탐지 API", lifespan=lifespan)


def read_image(data):
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "사진이 너무 큽니다. 2,500만 화소 이하로 줄여 주세요.")
        # 휴대폰 사진은 회전 정보가 따로 저장되므로 보이는 방향으로 돌린다
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "사진을 읽을 수 없습니다. JPG, PNG, WEBP 파일을 올려 주세요.")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(HERE / "static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(description="JPG, PNG, WEBP. 10MB 이하")):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "파일이 10MB보다 큽니다.")
    rgb = read_image(data)
    with lock:
        start = time.perf_counter()
        pills = request.app.state.model.predict(rgb)
        elapsed = time.perf_counter() - start
    return {
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "inference_ms": round(elapsed * 1000),
        "pills": pills,
    }
