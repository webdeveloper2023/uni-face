from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import MATCH_THRESHOLD
from .face_service import FaceService

app = FastAPI(
    title="UniFace API",
    description="Yuborilgan rasmni saqlangan reference rasm bilan solishtiradigan face verification API.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_service = FaceService()


@app.get("/")
def health() -> dict:
    return {
        "status": "ok",
        "reference_set": face_service.has_reference(),
        "threshold": MATCH_THRESHOLD,
    }


@app.post("/reference")
async def set_reference(file: UploadFile = File(...)) -> dict:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Bo'sh fayl yuborildi.")
    try:
        return face_service.set_reference(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/verify")
async def verify(
    file: UploadFile = File(...),
    threshold: float = Query(default=MATCH_THRESHOLD, ge=-1.0, le=1.0),
) -> JSONResponse:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Bo'sh fayl yuborildi.")
    try:
        result = face_service.verify(image_bytes, threshold=threshold)
        return JSONResponse(result)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/detect")
async def detect(file: UploadFile = File(...)) -> dict:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Bo'sh fayl yuborildi.")
    try:
        return face_service.detect(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
