"""
face-rec (dlib) o'rnini bosuvchi DROP-IN API — ichida ArcFace (uniface) ishlaydi.

face-rec bilan bir xil shartnoma:
  POST /compare-faces/   body: {"url1": "...", "url2": "..."}
                          (yoki {"origin_image": "...", "real_image": "..."})
  POST /check-face        (xuddi shu)

Javob formati ham bir xil:
  {"status": 1, "data": {"match": bool, "accuracy": float}, "message": {...}}

Farqi: dlib (128-d, euclidean) o'rniga ArcFace (512-d, cosine similarity) —
aniqroq va tezroq. `match` cosine chegarasi orqali, `accuracy` esa 0-100 foiz.

Ishga tushirish (face-rec dagidek):
  gunicorn -w 2 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8555 compat_app:app
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from math import isfinite
from typing import Optional
from urllib.parse import urlparse

import cv2
import numpy as np
from aiohttp import ClientSession, ClientTimeout, TCPConnector
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from uniface import FaceAnalyzer, MiniFASNet

# ---------------------------------------------------------------------------
# Sozlamalar
# ---------------------------------------------------------------------------
# Cosine similarity chegarasi — bundan yuqori bo'lsa "bir xil odam".
# ArcFace uchun 0.35-0.45 amaliy standart.
MATCH_THRESHOLD = float(os.getenv("UNIFACE_MATCH_THRESHOLD", "0.40"))
# Juda katta rasmlarni cheklash (tezlik uchun); 0 = cheklash yo'q.
MAX_IMAGE_SIZE = int(os.getenv("UNIFACE_MAX_IMAGE_SIZE", "1024"))
HTTP_TIMEOUT = float(os.getenv("UNIFACE_HTTP_TIMEOUT", "10"))
CACHE_CAPACITY = int(os.getenv("UNIFACE_CACHE_CAPACITY", "100"))

# --- Anti-spoofing (MiniFASNet) ---
# Foto/ekran bilan aldashni aniqlaydi. DROP-IN kontraktni buzmaslik uchun
# DEFAULT O'CHIQ. Yoqilsa, faqat 2-rasm (jonli kadr = real_image / url2)
# tekshiriladi — saqlangan ID fotosi (1-rasm) tekshirilmaydi.
ANTISPOOF_ENABLED = os.getenv("UNIFACE_ANTISPOOF_ENABLED", "0").lower() not in (
    "0",
    "false",
    "no",
)
ANTISPOOF_MIN_CONFIDENCE = float(os.getenv("UNIFACE_ANTISPOOF_MIN_CONFIDENCE", "0.0"))

app = FastAPI(title="UniFace compare API (face-rec drop-in)")
_http_session: Optional[ClientSession] = None

# Model bir marta yuklanadi (har gunicorn worker'da)
analyzer = FaceAnalyzer()
spoofer = MiniFASNet() if ANTISPOOF_ENABLED else None


# ---------------------------------------------------------------------------
# LRU kesh (yuklab olingan rasmlar uchun) — face-rec dagidek
# ---------------------------------------------------------------------------
class LRUCache:
    def __init__(self, capacity: int = 100):
        self.cache: OrderedDict = OrderedDict()
        self.capacity = capacity

    async def get(self, key):
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        return self.cache[key]

    async def set(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)


cache = LRUCache(CACHE_CAPACITY)


# ---------------------------------------------------------------------------
# So'rov modeli
# ---------------------------------------------------------------------------
class CompareRequest(BaseModel):
    url1: Optional[str] = None
    url2: Optional[str] = None
    origin_image: Optional[str] = None
    real_image: Optional[str] = None


def build_request_headers(url: str, extra_headers: Optional[dict] = None) -> dict:
    base_headers = {
        "User-Agent": "Mozilla/5.0 (compatible; uniface-compat/1.0)",
        "Accept": "image/*,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.8,ru;q=0.7,uz;q=0.6",
    }
    parsed = urlparse(url)
    if parsed.scheme and parsed.netloc:
        base_headers["Referer"] = f"{parsed.scheme}://{parsed.netloc}/"
        base_headers["Origin"] = f"{parsed.scheme}://{parsed.netloc}"
    if extra_headers:
        base_headers.update(extra_headers)
    return base_headers


@app.on_event("startup")
async def startup_event():
    global _http_session
    timeout = ClientTimeout(total=HTTP_TIMEOUT)
    connector = TCPConnector(limit=100, ttl_dns_cache=300)
    _http_session = ClientSession(timeout=timeout, connector=connector)


@app.on_event("shutdown")
async def shutdown_event():
    global _http_session
    if _http_session is not None and not _http_session.closed:
        await _http_session.close()
    _http_session = None


async def read_image_from_url(
    url: str, headers: Optional[dict] = None
) -> Optional[np.ndarray]:
    cached_image = await cache.get(url)
    if cached_image is not None:
        return cached_image

    merged_headers = build_request_headers(url, headers)

    session = _http_session
    if session is None or session.closed:
        session = ClientSession(timeout=ClientTimeout(total=HTTP_TIMEOUT))

    try:
        header_variants = [
            merged_headers,
            {**merged_headers, "Cache-Control": "no-cache", "Pragma": "no-cache"},
        ]
        for attempt_headers in header_variants:
            async with session.get(
                url, headers=attempt_headers, allow_redirects=True
            ) as response:
                if response.status >= 400:
                    body = await response.text()
                    print(
                        f"Error reading image from URL {url}: "
                        f"status={response.status} body={body[:200]}"
                    )
                    continue
                image_bytes = await response.read()
                image = cv2.imdecode(
                    np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR
                )
                if image is not None:
                    await cache.set(url, image)
                    return image
        return None
    except Exception as e:
        print(f"Error reading image from URL {url}: {str(e)}")
        return None


def resize_image(image: np.ndarray, max_size: int = MAX_IMAGE_SIZE) -> np.ndarray:
    if max_size <= 0:
        return image
    h, w = image.shape[:2]
    m = max(w, h)
    if m <= max_size:
        return image
    s = max_size / m
    return cv2.resize(
        image, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA
    )


def get_embedding(image: np.ndarray) -> tuple[Optional[np.ndarray], bool, object]:
    """ArcFace embedding (normallashtirilgan). (embedding, no_face, face) qaytaradi."""
    try:
        faces = analyzer.analyze(image)
        if not faces:
            return None, True, None

        # eng katta yuz
        def area(f):
            x1, y1, x2, y2 = f.bbox
            return (x2 - x1) * (y2 - y1)

        face = max(faces, key=area)
        if face.embedding is None:
            return None, True, None

        emb = np.asarray(face.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm == 0 or not isfinite(norm):
            return None, True, None
        return emb / norm, False, face
    except Exception as e:
        print(f"Error extracting embedding: {str(e)}")
        return None, True, None


def is_spoof(image: np.ndarray, face) -> tuple[bool, float]:
    """Anti-spoofing: (is_spoof, confidence). Spoofer o'chiq bo'lsa hech qachon spoof emas."""
    if spoofer is None or face is None:
        return False, 1.0
    result = spoofer.predict(image, face.bbox)
    is_real = bool(result.is_real)
    confidence = float(result.confidence)
    if is_real and confidence < ANTISPOOF_MIN_CONFIDENCE:
        is_real = False
    return (not is_real), confidence


def compare_embeddings(emb1: np.ndarray, emb2: np.ndarray) -> dict:
    similarity = float(np.dot(emb1, emb2))  # [-1, 1]
    accuracy = round(max(0.0, similarity) * 100.0, 2)  # 0-100 foiz
    match = bool(similarity >= MATCH_THRESHOLD)
    if match:
        message = {
            "eng": "Successful.",
            "uzb": "Muvaffaqiyatli.",
            "rus": "Успешный.",
            "kril": "Муваффақиятли.",
        }
    else:
        message = {
            "eng": "Did not match.",
            "uzb": "Mos Kelmadi.",
            "rus": "Не совпало.",
            "kril": "Мос Келмади.",
        }
    return {
        "status": 1,
        "data": {"match": match, "accuracy": accuracy},
        "message": message,
    }


def extract_urls(payload: CompareRequest) -> tuple[Optional[str], Optional[str]]:
    if payload.url1 or payload.url2:
        return payload.url1, payload.url2
    if payload.origin_image or payload.real_image:
        return payload.origin_image, payload.real_image
    return None, None


@app.post("/compare-faces/")
async def compare_faces_api(payload: CompareRequest, http_request: Request):
    url1, url2 = extract_urls(payload)
    if not url1 or not url2:
        return {
            "status": 0,
            "message": {
                "eng": "Both image URLs are required.",
                "uzb": "Ikkala rasm manzili ham talab qilinadi.",
                "rus": "Требуются два URL изображения.",
                "kril": "Иккала расм манзили ҳам талаб қилинади.",
            },
        }

    auth_header = http_request.headers.get("Authorization")
    forward_headers = {"Authorization": auth_header} if auth_header else {}

    image1, image2 = await asyncio.gather(
        read_image_from_url(url1, headers=forward_headers),
        read_image_from_url(url2, headers=forward_headers),
    )
    if image1 is None or image2 is None:
        return {
            "status": 0,
            "message": {
                "eng": "Failed to process one or both images.",
                "uzb": "Bir yoki ikkala rasmga ishlov berilmadi.",
                "rus": "Не удалось обработать одно или оба изображения..",
                "kril": "Бир ёки иккала расмга ишлов берилмади.",
            },
        }

    image1 = resize_image(image1)
    image2 = resize_image(image2)

    emb1, no_face1, _ = get_embedding(image1)
    emb2, no_face2, face2 = get_embedding(image2)
    if no_face1 or no_face2:
        msg1 = {
            "eng": "Please ensure that image 1 does not have a mask obscuring the face.",
            "uzb": "Iltimos, 1-rasmda yuzni to'sib qo'yadigan niqob yo'qligiga ishonch hosil qiling.",
            "rus": "Пожалуйста, убедитесь, что на изображении 1 нет маски, закрывающей лицо..",
            "kril": "Илтимос, 1-расмда юзни тўсиб қўядиган ниқоб йўқлигига ишонч ҳосил қилинг.",
        }
        msg2 = {
            "eng": "Please ensure that image 2 does not have a mask obscuring the face.",
            "uzb": "Iltimos, 2-rasmda yuzni to'sib qo'yadigan niqob yo'qligiga ishonch hosil qiling.",
            "rus": "Пожалуйста, убедитесь, что на изображении 2 нет маски, закрывающей лицо..",
            "kril": "Илтимос, 2-расмда юзни тўсиб қўядиган ниқоб йўқлигига ишонч ҳосил қилинг.",
        }
        return {"status": 0, "message": msg1 if no_face1 else msg2}

    # Anti-spoofing: faqat 2-rasm (jonli kadr) tekshiriladi (yoqilgan bo'lsa)
    spoofed, _live_conf = is_spoof(image2, face2)
    if spoofed:
        return {
            "status": 0,
            "message": {
                "eng": "Spoof detected (photo/screen). Please use a live face.",
                "uzb": "Soxta yuz aniqlandi (foto/ekran). Iltimos, jonli yuzdan foydalaning.",
                "rus": "Обнаружена подделка (фото/экран). Используйте живое лицо.",
                "kril": "Сохта юз аниқланди (фото/экран). Илтимос, жонли юздан фойдаланинг.",
            },
        }

    return compare_embeddings(emb1, emb2)


@app.post("/check-face")
async def check_face_api(payload: CompareRequest, http_request: Request):
    return await compare_faces_api(payload, http_request)


@app.get("/")
def health():
    return {"status": "ok", "engine": "uniface/ArcFace", "threshold": MATCH_THRESHOLD}


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"message": "An internal server error occurred."},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8555)
