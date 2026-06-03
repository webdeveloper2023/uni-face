# UniFace — `face-rec` o'rnini bosuvchi (drop-in)

Bu repo `face-rec` (dlib) servisini **hech narsa o'zgartirmasdan** almashtira oladi.
API, so'rov va javob formati bir xil — faqat ichida dlib o'rniga **ArcFace**
(uniface) ishlaydi (aniqroq va tezroq).

## Endpoint'lar (face-rec bilan bir xil)

| Endpoint | Method | Body |
|---|---|---|
| `/compare-faces/` | POST | `{"url1": "...", "url2": "..."}` |
| `/check-face` | POST | xuddi shu |

`url1/url2` o'rniga `origin_image/real_image` ham qabul qilinadi.
`Authorization` header rasm yuklab olishda forward qilinadi.

### Javob (bir xil format)

```json
{
  "status": 1,
  "data": { "match": true, "accuracy": 87.34 },
  "message": { "eng": "Successful.", "uzb": "Muvaffaqiyatli.", "rus": "...", "kril": "..." }
}
```

- `match` — cosine similarity `UNIFACE_MATCH_THRESHOLD` (default `0.40`) dan yuqori bo'lsa `true`.
- `accuracy` — 0–100 foiz (cosine similarity asosida; yuqori = o'xshashroq).
- Yuz topilmasa / niqob bo'lsa → `status: 0` + tegishli xabar (face-rec dagidek).

## Ishga tushirish (Docker — face-rec dagidek)

```bash
docker-compose -f prod.yml up -d --build
docker-compose -f prod.yml logs app
```

- App: `8555` porti (face-rec bilan bir xil)
- Nginx: `88` porti

> Mavjud face-rec'ni almashtirish: shu repodan `prod.yml` bilan ko'taring —
> port (8555/88) va so'rov/javob bir xil bo'lgani uchun chaqiruvchi tomon
> kodini o'zgartirmaysiz.

## Sozlamalar (env)

| O'zgaruvchi | Default | Tavsif |
|---|---|---|
| `UNIFACE_MATCH_THRESHOLD` | `0.40` | Cosine chegarasi (match shu qiymatdan yuqori bo'lsa) |
| `UNIFACE_MAX_IMAGE_SIZE` | `1024` | Katta rasmlarni shu o'lchamgacha kichraytirish (0 = yo'q) |
| `UNIFACE_HTTP_TIMEOUT` | `10` | Rasm yuklab olish timeouti (s) |
| `UNIFACE_CACHE_CAPACITY` | `100` | Yuklab olingan rasmlar LRU kesh hajmi |

## Eslatma

- Modellar Docker image ichiga **build paytida** yuklab olinadi (birinchi so'rov tez bo'lishi uchun).
- Worker soni `Dockerfile` da `-w 2`. ArcFace bitta inference uchun barcha CPU
  yadrolarini ishlatadi — shu sabab worker kam. Kerak bo'lsa `WEB_CONCURRENCY`
  yoki `Dockerfile` `-w` orqali o'zgartiring.
- Eski mahsulot endpoint'lari (`/`, `/reference`, `/verify`, `/detect`) alohida
  `app/main.py` da qoladi — bu compat servis unga tegmaydi.
