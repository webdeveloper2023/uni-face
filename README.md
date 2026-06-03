# UniFace API

[yakhyo/uniface](https://github.com/yakhyo/uniface) kutubxonasi asosida qurilgan
oddiy **Face Verification API**. Foydalanuvchi rasm yuboradi — API uni avval
saqlab qo'yilgan **reference** rasm bilan solishtiradi va bir xil odammi yoki
yo'qligini qaytaradi.

## Ishlash printsipi

1. Server ishga tushganda `reference/reference.jpg` mavjud bo'lsa, uning yuz
   embedding'i xotiraga olinadi.
2. `POST /reference` orqali yangi reference rasm yuklash mumkin.
3. `POST /verify` ga yuborilgan rasmdagi yuz embedding'i reference bilan
   **cosine similarity** orqali solishtiriladi.
4. Natija: `match: true/false`, `similarity` va `confidence`.

Yuz tahlili ostida [`uniface.FaceAnalyzer`](https://github.com/yakhyo/uniface)
ishlatiladi (default: SCRFD 500M + ArcFace MobileNet).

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

> Birinchi ishga tushishda `uniface` modellarni `~/.uniface/models` ga avtomatik
> yuklab oladi.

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
curl -X POST http://localhost:8000/reference \
  -F "file=@person.jpg"
```

### `POST /verify`
Yuborilgan rasmni reference bilan solishtiradi.

```bash
curl -X POST "http://localhost:8000/verify?threshold=0.4" \
  -F "file=@unknown.jpg"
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

> **Anti-spoofing (MiniFASNet):** `/verify` da yuborilgan rasm foto/ekran
> orqali aldash (presentation attack) emasligini tekshiradi. `live: false`
> bo'lsa, o'xshashlikdan qat'i nazar `match` ham `false` bo'ladi. Frontend
> liveness oqimi bilan birga kuchli himoya beradi. `UNIFACE_ANTISPOOF_ENABLED=0`
> bilan o'chirish mumkin.

### `POST /detect`
Rasmdagi barcha yuzlarning bbox'ini qaytaradi (qo'shimcha — debug uchun).

```bash
curl -X POST http://localhost:8000/detect -F "file=@group.jpg"
```

## Sozlamalar

| O'zgaruvchi | Default | Tavsif |
|---|---|---|
| `UNIFACE_MATCH_THRESHOLD` | `0.40` | Cosine similarity chegarasi |
| `UNIFACE_ANTISPOOF_ENABLED` | `1` | Anti-spoofing (MiniFASNet) yoqilganmi (`0` = o'chiq) |
| `UNIFACE_ANTISPOOF_MIN_CONFIDENCE` | `0.0` | Jonlilik uchun minimal model ishonchi |
| `UNIFACE_CACHE_DIR` | `~/.uniface/models` | Modellar cache papkasi |

## Litsenziya

MIT — `uniface` litsenziyasiga mos. Modellar uchun
[uniface litsenziya hujjati](https://yakhyo.github.io/uniface/license-attribution/)
ni tekshiring.
