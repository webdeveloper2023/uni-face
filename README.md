# UniFace API

[yakhyo/uniface](https://github.com/yakhyo/uniface) kutubxonasi asosida qurilgan
**Face Verification API**. Yuborilgan rasmdagi yuzni saqlangan **reference** rasm
bilan solishtiradi va bir xil odammi yoki yo'qligini qaytaradi. Qo'shimcha sifatida
**anti-spoofing** (foto/ekran bilan aldashni aniqlash) ham bor.

**Texnologiya:** FastAPI · uniface (SCRFD detektor + ArcFace recognizer) ·
MiniFASNet (anti-spoofing) · ONNX Runtime (CPU yoki GPU/CUDA).

## Loyiha ikki servisdan iborat

| Servis | Fayl | Vazifasi | Holat |
|---|---|---|---|
| **Verify API** | `app/main.py` | Reference rasmga solishtirish (`/verify`, `/reference`, `/detect`) + anti-spoofing | reference'ni diskka saqlaydi |
| **Compare API** (face-rec drop-in) | `compat_app.py` | Ikki URL'dagi yuzni solishtirish (`/compare-faces/`) | stateless — saqlamaydi |

> Compat servis (`compat_app.py`) — eski **face-rec** servisining o'rnini bosadi.
> Batafsil: [COMPAT.md](COMPAT.md).

## Ishlash printsipi (Verify API)

1. Server ishga tushganda `reference/reference.jpg` mavjud bo'lsa, uning yuz
   embedding'i xotiraga olinadi.
2. `POST /reference` orqali yangi reference rasm yuklanadi.
3. `POST /verify` ga yuborilgan rasm:
   - **MiniFASNet** bilan jonlilik (foto/ekran emasligi) tekshiriladi,
   - yuz embedding'i reference bilan **cosine similarity** orqali solishtiriladi.
4. Natija: `match`, `similarity`, `confidence`, `live`, `live_confidence`.
   Soxta yuz aniqlansa (`live: false`), o'xshashlikdan qat'i nazar `match: false`.

## O'rnatish

```bash
git clone https://github.com/webdeveloper2023/uni-face.git
cd uni-face

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> Birinchi ishga tushishda `uniface` modellarni (SCRFD, ArcFace, MiniFASNet)
> `~/.uniface/models` ga avtomatik yuklab oladi.

## Ishga tushirish

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger hujjati: <http://localhost:8000/docs>

## Endpoint'lar

### `GET /`
Server holati va reference o'rnatilganligini qaytaradi.

```json
{ "status": "ok", "reference_set": true, "threshold": 0.4 }
```

### `POST /reference`
Reference (taqqoslash uchun asos) rasmni saqlaydi.

```bash
curl -X POST http://localhost:8000/reference -F "file=@person.jpg"
```

### `POST /verify`
Yuborilgan rasmni reference bilan solishtiradi (+ anti-spoofing).

```bash
curl -X POST "http://localhost:8000/verify?threshold=0.4" -F "file=@unknown.jpg"
```

Javob:

```json
{
  "match": true,
  "similarity": 0.71,
  "confidence": 0.855,
  "threshold": 0.4,
  "live": true,
  "live_confidence": 0.976
}
```

> **Anti-spoofing (MiniFASNet):** rasm foto/ekran orqali aldash (presentation
> attack) emasligini tekshiradi. `live: false` bo'lsa, `match` ham `false`
> bo'ladi. `UNIFACE_ANTISPOOF_ENABLED=0` bilan o'chirish mumkin.

### `POST /detect`
Rasmdagi barcha yuzlarning bbox'ini qaytaradi (debug uchun).

```bash
curl -X POST http://localhost:8000/detect -F "file=@group.jpg"
```

## Sozlamalar (environment)

| O'zgaruvchi | Default | Tavsif |
|---|---|---|
| `UNIFACE_MATCH_THRESHOLD` | `0.40` | Cosine similarity chegarasi (bundan yuqori = mos) |
| `UNIFACE_ANTISPOOF_ENABLED` | `1` | Anti-spoofing (MiniFASNet) yoqilganmi (`0` = o'chiq) |
| `UNIFACE_ANTISPOOF_MIN_CONFIDENCE` | `0.0` | Jonlilik uchun minimal model ishonchi (qattiqroq: masalan `0.6`) |
| `UNIFACE_PROVIDERS` | `CPUExecutionProvider` | ONNX execution providers (GPU uchun pastga qarang) |
| `UNIFACE_CACHE_DIR` | `~/.uniface/models` | Modellar cache papkasi |

> **Chegara (threshold) haqida:** ArcFace cosine shkalasi — bir xil odam odatda
> `0.40–0.75`, boshqa odam `0.00–0.30`. Talabalar (ID foto ↔ jonli kamera) uchun
> `0.40` muvozanatli; davomat uchun `0.35–0.40`, imtihon uchun `0.45–0.50`.

## GPU (CUDA) bilan ishlash

Kod CPU va GPU'da ishlaydi — faqat `UNIFACE_PROVIDERS` env va `onnxruntime-gpu`
kerak.

```bash
# requirements.gpu.txt o'rnatilgan bo'lishi kerak (onnxruntime-gpu + CUDA libs)
UNIFACE_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> **Muhim:** `onnxruntime 1.26` **cuDNN 9.8** bilan ishlaydi; eng yangi cuDNN 9.23
> `CUDNN_BACKEND_API_FAILED` xatosini berib CPU'ga qaytadi. `requirements.gpu.txt`
> da cuDNN 9.8 pin qilingan.
>
> O'lchov (RTX 4060 Ti): sof model **~11 ms** (GPU) ↔ **~40 ms** (CPU) — ~4–18× tez.

## Docker

```bash
# CPU (compat /compare-faces servisi — port 8555 + nginx 88)
docker compose -f prod.yml up -d --build

# GPU (verify API — port 8000, --gpus all)
docker compose -f prod.gpu.yml up -d --build
```

## Loyiha tuzilishi

```
uni-face/
├── app/
│   ├── main.py          # Verify API (/verify, /reference, /detect)
│   ├── face_service.py  # SCRFD + ArcFace + MiniFASNet mantig'i
│   └── config.py        # env sozlamalari
├── compat_app.py        # face-rec drop-in (/compare-faces) — COMPAT.md
├── requirements.txt     # CPU bog'liqliklari
├── requirements.gpu.txt # GPU (onnxruntime-gpu + CUDA/cuDNN 9.8)
├── Dockerfile           # CPU image (compat servis)
├── Dockerfile.gpu       # GPU image (CUDA)
├── prod.yml             # CPU compose (app + nginx)
├── prod.gpu.yml         # GPU compose (--gpus all)
├── load_test.py         # nagruzka testi
└── reference/           # reference.jpg shu yerda saqlanadi
```

## Frontend

Test/demo frontend alohida repozitoriyda: **uni-face-front** (Vite + React).
Kameradan rasm olib, `/verify` ga yuboradi va natijani ko'rsatadi.

## Litsenziya

MIT — `uniface` litsenziyasiga mos. Modellar uchun
[uniface litsenziya hujjati](https://yakhyo.github.io/uniface/license-attribution/)
ni tekshiring.
