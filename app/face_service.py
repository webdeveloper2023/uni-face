from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from uniface import ArcFace, FaceAnalyzer, MiniFASNet, SCRFD

from .config import (
    ANTISPOOF_ENABLED,
    ANTISPOOF_MIN_CONFIDENCE,
    ONNX_PROVIDERS,
    REFERENCE_IMAGE_PATH,
)

# CUDA/TensorRT tanlangan bo'lsa, nvidia paketlaridagi CUDA/cuDNN DLL larini
# yuklab olamiz (onnxruntime ularni topa olishi uchun).
if any("CUDA" in p or "Tensorrt" in p for p in ONNX_PROVIDERS):
    try:
        import onnxruntime as _ort

        _ort.preload_dlls()
    except Exception:
        pass


class FaceService:
    def __init__(self) -> None:
        # Detector (SCRFD) + recognizer (ArcFace) ni tanlangan providers bilan
        # quramiz — shu orqali CPU yoki GPU (CUDA) ishlatiladi.
        self._analyzer = FaceAnalyzer(
            detector=SCRFD(providers=ONNX_PROVIDERS),
            recognizer=ArcFace(providers=ONNX_PROVIDERS),
        )
        # Anti-spoofing modeli (foto/ekran bilan aldashni aniqlaydi).
        self._spoofer = (
            MiniFASNet(providers=ONNX_PROVIDERS) if ANTISPOOF_ENABLED else None
        )
        self._reference_embedding: np.ndarray | None = None
        self._lock = Lock()
        self._load_reference_if_exists()

    def _load_reference_if_exists(self) -> None:
        if REFERENCE_IMAGE_PATH.exists():
            try:
                image = self._read_image(REFERENCE_IMAGE_PATH.read_bytes())
                self._reference_embedding = self._extract_embedding(image)
            except Exception:
                self._reference_embedding = None

    @staticmethod
    def _read_image(image_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Rasm formatini o'qib bo'lmadi (jpg/png yuboring).")
        return image

    def _primary_face(self, image: np.ndarray):
        """Rasmdagi eng katta yuzni qaytaradi (yuz bo'lmasa ValueError)."""
        faces = self._analyzer.analyze(image)
        if not faces:
            raise ValueError("Rasmda yuz topilmadi.")

        def area(face):
            x1, y1, x2, y2 = face.bbox
            return (x2 - x1) * (y2 - y1)

        return max(faces, key=area)

    @staticmethod
    def _normalize_embedding(face) -> np.ndarray:
        if face.embedding is None:
            raise ValueError("Yuz embedding'ini olishning iloji bo'lmadi.")
        emb = face.embedding.astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm == 0:
            raise ValueError("Yuz embedding'i bo'sh chiqdi.")
        return emb / norm

    def _extract_embedding(self, image: np.ndarray) -> np.ndarray:
        return self._normalize_embedding(self._primary_face(image))

    def _check_liveness(self, image: np.ndarray, bbox) -> tuple[bool, float]:
        """Anti-spoofing: (is_real, confidence) qaytaradi."""
        if self._spoofer is None:
            return True, 1.0
        result = self._spoofer.predict(image, bbox)
        is_real = bool(result.is_real)
        confidence = float(result.confidence)
        if is_real and confidence < ANTISPOOF_MIN_CONFIDENCE:
            is_real = False
        return is_real, confidence

    def set_reference(self, image_bytes: bytes) -> dict:
        image = self._read_image(image_bytes)
        embedding = self._extract_embedding(image)
        with self._lock:
            Path(REFERENCE_IMAGE_PATH).write_bytes(image_bytes)
            self._reference_embedding = embedding
        return {"ok": True, "message": "Reference rasm muvaffaqiyatli saqlandi."}

    def has_reference(self) -> bool:
        return self._reference_embedding is not None

    def verify(self, image_bytes: bytes, threshold: float) -> dict:
        if self._reference_embedding is None:
            raise RuntimeError(
                "Reference rasm o'rnatilmagan. Avval POST /reference orqali yuklang."
            )

        image = self._read_image(image_bytes)
        face = self._primary_face(image)

        # Anti-spoofing: foto/ekran bilan aldashni tekshiramiz
        is_real, live_confidence = self._check_liveness(image, face.bbox)

        probe_embedding = self._normalize_embedding(face)
        similarity = float(np.dot(self._reference_embedding, probe_embedding))
        # cosine similarity [-1, 1] — masofani [0, 1] ga keltiramiz
        confidence = float((similarity + 1.0) / 2.0)

        # Soxta yuz aniqlansa, o'xshashlikdan qat'i nazar match=false
        match = bool(similarity >= threshold and is_real)
        return {
            "match": match,
            "similarity": similarity,
            "confidence": confidence,
            "threshold": threshold,
            "live": is_real,
            "live_confidence": live_confidence,
        }

    def detect(self, image_bytes: bytes) -> dict:
        image = self._read_image(image_bytes)
        faces = self._analyzer.analyze(image)
        results = []
        for face in faces:
            x1, y1, x2, y2 = [float(v) for v in face.bbox]
            results.append(
                {
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "confidence": float(getattr(face, "confidence", 0.0) or 0.0),
                }
            )
        return {"count": len(results), "faces": results}
