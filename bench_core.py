"""uni-face (uniface: SCRFD+ArcFace) yadro pipeline tezligini o'lchaydi — HTTP siz."""
import sys, time, statistics
import cv2, numpy as np
from uniface import FaceAnalyzer

IMG = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50

analyzer = FaceAnalyzer()


def embedding(image):
    faces = analyzer.analyze(image)
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return f.embedding


raw = cv2.imread(IMG)
print(f"Rasm o'lchami (asl): {raw.shape[1]}x{raw.shape[0]}  (uni-face to'liq o'lchamda ishlaydi)")

for _ in range(8):
    embedding(raw)

ts = []
for _ in range(N):
    t = time.perf_counter()
    e = embedding(raw)
    ts.append((time.perf_counter() - t) * 1000)
assert e is not None, "Yuz topilmadi!"

med = statistics.median(ts)
print(f"\n[uni-face / SCRFD+ArcFace]  1 ta rasmdan embedding:")
print(f"  median = {med:.1f} ms | min = {min(ts):.1f} | max = {max(ts):.1f} | avg = {statistics.mean(ts):.1f}")
print(f"  -> ~{1000/med:.1f} rasm/s (barcha yadrolar, ketma-ket)")
print(f"  Eslatma: reference embedding keshlanadi -> 1 'verify' = 1 ta embedding -> ~{1000/med:.1f} verify/s")
