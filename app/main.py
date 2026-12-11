from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.detector import VehicleDetector

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = VehicleDetector()
    yield


app = FastAPI(
    title="Vehicle Detection API",
    version="0.1.0",
    description="Nhận diện phương tiện giao thông trong ảnh bằng YOLOv8",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_PAGE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ ảnh JPEG hoặc PNG")

    data = await file.read()
    try:
        detections = app.state.detector.predict_bytes(data)
    except Exception:
        raise HTTPException(status_code=400, detail="Không đọc được ảnh")

    return {"count": len(detections), "detections": detections}