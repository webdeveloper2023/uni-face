"""
UniFace /verify endpoint uchun oddiy nagruzka (load) testi.

Bir nechta concurrency darajasida throughput (req/s) va latency'ni o'lchaydi.
Probe sifatida saqlangan reference rasm yuboriladi.

Ishga tushirish:
    .venv/Scripts/python.exe load_test.py
"""

from __future__ import annotations

import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
VERIFY_URL = f"{BASE_URL}/verify"
IMAGE_PATH = Path(__file__).parent / "reference" / "reference.jpg"

# Har bir concurrency darajasi uchun nechta so'rov yuboriladi
REQUESTS_PER_LEVEL = 80
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16]
WARMUP_REQUESTS = 15


def percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def one_request(image_bytes: bytes) -> tuple[bool, float, int]:
    t0 = time.perf_counter()
    try:
        r = requests.post(
            VERIFY_URL,
            files={"file": ("probe.jpg", image_bytes, "image/jpeg")},
            timeout=60,
        )
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        return r.status_code == 200, dt, r.status_code
    except Exception:
        dt = (time.perf_counter() - t0) * 1000.0
        return False, dt, 0


def run_level(image_bytes: bytes, concurrency: int, total: int) -> dict:
    latencies: list[float] = []
    ok_count = 0
    errors: dict[int, int] = {}

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one_request, image_bytes) for _ in range(total)]
        for fut in as_completed(futures):
            ok, dt, code = fut.result()
            latencies.append(dt)
            if ok:
                ok_count += 1
            else:
                errors[code] = errors.get(code, 0) + 1
    wall = time.perf_counter() - wall_start

    return {
        "concurrency": concurrency,
        "total": total,
        "ok": ok_count,
        "errors": errors,
        "wall_s": wall,
        "rps": ok_count / wall if wall > 0 else 0.0,
        "avg_ms": statistics.mean(latencies) if latencies else 0.0,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "min_ms": min(latencies) if latencies else 0.0,
        "max_ms": max(latencies) if latencies else 0.0,
    }


def main() -> None:
    if not IMAGE_PATH.exists():
        raise SystemExit(f"Rasm topilmadi: {IMAGE_PATH} — avval reference yuklang.")

    image_bytes = IMAGE_PATH.read_bytes()
    print(f"Backend : {BASE_URL}")
    print(f"Rasm    : {IMAGE_PATH.name} ({len(image_bytes) / 1024:.0f} KB)")
    print(f"So'rov  : har bir darajada {REQUESTS_PER_LEVEL} ta\n")

    # Sog'liqni tekshirish
    try:
        h = requests.get(f"{BASE_URL}/", timeout=5).json()
        print(f"Health  : {h}\n")
        if not h.get("reference_set"):
            raise SystemExit("Reference o'rnatilmagan — avval rasm yuklang.")
    except Exception as e:
        raise SystemExit(f"Backendga ulanib bo'lmadi: {e}")

    # Isitish (warm-up)
    print(f"Warm-up : {WARMUP_REQUESTS} ta so'rov...")
    for _ in range(WARMUP_REQUESTS):
        one_request(image_bytes)

    header = (
        f"{'conc':>4} | {'rps':>7} | {'avg ms':>8} | {'p50':>7} | "
        f"{'p95':>7} | {'p99':>7} | {'max':>7} | {'ok/total':>9}"
    )
    print("\n" + header)
    print("-" * len(header))

    results = []
    for c in CONCURRENCY_LEVELS:
        res = run_level(image_bytes, c, REQUESTS_PER_LEVEL)
        results.append(res)
        err_note = f"  err={res['errors']}" if res["errors"] else ""
        print(
            f"{res['concurrency']:>4} | {res['rps']:>7.2f} | {res['avg_ms']:>8.1f} | "
            f"{res['p50_ms']:>7.1f} | {res['p95_ms']:>7.1f} | {res['p99_ms']:>7.1f} | "
            f"{res['max_ms']:>7.1f} | {res['ok']:>4}/{res['total']:<4}{err_note}"
        )

    best = max(results, key=lambda r: r["rps"])
    print(
        f"\nEng yuqori throughput: {best['rps']:.2f} req/s "
        f"(concurrency={best['concurrency']})"
    )
    print(
        f"O'rtacha javob vaqti (concurrency=1): "
        f"{results[0]['avg_ms']:.1f} ms  ->  ~{results[0]['rps']:.2f} req/s ketma-ket"
    )


if __name__ == "__main__":
    main()
