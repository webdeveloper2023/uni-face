from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DIR = BASE_DIR / "reference"
REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_IMAGE_PATH = REFERENCE_DIR / "reference.jpg"

# Cosine similarity chegarasi — bundan yuqori bo'lsa, bir xil odam deb tan olinadi.
# ArcFace uchun 0.35-0.45 oralig'i amaliy standart.
MATCH_THRESHOLD = float(os.getenv("UNIFACE_MATCH_THRESHOLD", "0.40"))

# --- Anti-spoofing (MiniFASNet) ---
# Foto/ekran bilan aldashni (presentation attack) aniqlaydi.
# Yoqilgan bo'lsa, /verify da soxta yuz aniqlansa match=false bo'ladi.
ANTISPOOF_ENABLED = os.getenv("UNIFACE_ANTISPOOF_ENABLED", "1").lower() not in (
    "0",
    "false",
    "no",
)
# is_real qaroriga qo'shimcha minimal ishonch chegarasi (model confidence shundan
# past bo'lsa, soxta deb hisoblaymiz). 0.0 = faqat modelning is_real qaroriga ishonamiz.
ANTISPOOF_MIN_CONFIDENCE = float(os.getenv("UNIFACE_ANTISPOOF_MIN_CONFIDENCE", "0.0"))

# ONNX Runtime execution providers (vergul bilan ajratilgan).
# Default — CPU. GPU server uchun:
#   UNIFACE_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
ONNX_PROVIDERS = [
    p.strip()
    for p in os.getenv("UNIFACE_PROVIDERS", "CPUExecutionProvider").split(",")
    if p.strip()
]
