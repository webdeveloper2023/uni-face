FROM python:3.11-slim

# opencv runtime kutubxonalari
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# uniface (SCRFD + ArcFace) modellarini image ichiga oldindan yuklab olamiz —
# birinchi so'rov kechikmasligi va offline ishlashi uchun.
RUN python -c "from uniface import FaceAnalyzer; FaceAnalyzer()"

# face-rec bilan bir xil port (8555).
# uni-face ArcFace bitta inference uchun barcha yadrolarni ishlatadi, shu sabab
# worker soni kam (2) — oversubscription bo'lmasligi uchun. WEB_CONCURRENCY bilan
# o'zgartirsa bo'ladi.
CMD ["gunicorn", "-w", "2", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8555", "compat_app:app"]
