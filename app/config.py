from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DIR = BASE_DIR / "reference"
REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_IMAGE_PATH = REFERENCE_DIR / "reference.jpg"

# Cosine similarity chegarasi — bundan yuqori bo'lsa, bir xil odam deb tan olinadi.
# ArcFace uchun 0.35-0.45 oralig'i amaliy standart.
MATCH_THRESHOLD = float(os.getenv("UNIFACE_MATCH_THRESHOLD", "0.40"))

# Faqat CPU bilan ishlash uchun
ONNX_PROVIDERS = ["CPUExecutionProvider"]
