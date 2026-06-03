from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from uniface import FaceAnalyzer

from .config import ONNX_PROVIDERS, REFERENCE_IMAGE_PATH


class FaceService:
    def __init__(self) -> None:
        self._analyzer = FaceAnalyzer(providers=ONNX_PROVIDERS)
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

    def _extract_embedding(self, image: np.ndarray) -> np.ndarray:
        faces = self._analyzer.analyze(image)
        if not faces:
            raise ValueError("Rasmda yuz topilmadi.")

        # Eng katta yuzni tanlaymiz
        def area(face):
            x1, y1, x2, y2 = face.bbox
            return (x2 - x1) * (y2 - y1)

        face = max(faces, key=area)
        if face.embedding is None:
            raise ValueError("Yuz embedding'ini olishning iloji bo'lmadi.")

        emb = face.embedding.astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm == 0:
            raise ValueError("Yuz embedding'i bo'sh chiqdi.")
        return emb / norm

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
        probe_embedding = self._extract_embedding(image)
        similarity = float(np.dot(self._reference_embedding, probe_embedding))
        # cosine similarity [-1, 1] — masofani [0, 1] ga keltiramiz
        confidence = float((similarity + 1.0) / 2.0)
        return {
            "match": bool(similarity >= threshold),
            "similarity": similarity,
            "confidence": confidence,
            "threshold": threshold,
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
