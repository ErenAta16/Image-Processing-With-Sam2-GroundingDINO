# Web Arayüzü - Grounding DINO + SAM 2

Bu web arayüzü, Grounding DINO + SAM 2 sistemini kullanıcı dostu bir şekilde kullanmanızı sağlar.

## Özellikler

- 🖼️ **Görüntü Yükleme**: Sürükle-bırak veya tıklayarak görüntü yükleme
- 📝 **Metin Prompt**: Nesneleri metin komutlarıyla belirtme
- 🎚️ **Parametre Kontrolü**: Kutu ve metin eşiklerini ayarlama
- 🎨 **Görselleştirme**: Kutular ve maskeleri görüntüleme
- 📊 **Detaylı Sonuçlar**: Her tespit için güven skorları

## Kurulum

### 1. Backend Bağımlılıklarını Yükleyin

```bash
pip install -r backend/requirements.txt
```

### 2. Modellerin Hazır Olduğundan Emin Olun

Stage 2'de checkpoint dosyalarının indirildiğinden emin olun:
- `GroundingDINO/weights/groundingdino_swint_ogc.pth`
- `sam2/checkpoints/sam2_hiera_large.pt`

## Kullanım

### Backend'i Başlatın

```bash
python start_server.py
```

Backend `http://localhost:8000` adresinde çalışacaktır.

### Frontend'i Açın

1. `frontend/index.html` dosyasını tarayıcıda açın
2. Veya bir web sunucusu kullanın:

```bash
# Python ile basit sunucu
cd frontend
python -m http.server 8080
```

Sonra tarayıcıda `http://localhost:8080` adresine gidin.

## Kullanım Adımları

1. **Görüntü Yükle**: Sürükle-bırak veya tıklayarak bir görüntü seçin
2. **Prompt Girin**: Tespit etmek istediğiniz nesneleri yazın (örn: "cat . dog .")
3. **Parametreleri Ayarlayın** (isteğe bağlı):
   - Kutu Eşiği: Daha fazla/az tespit için
   - Metin Eşiği: Daha hassas/gevşek eşleşme için
   - Çoklu Maske: Belirsiz nesneler için
4. **İşle**: "İşle" butonuna tıklayın
5. **Sonuçları Görüntüle**: Kutular, maskeler ve detayları inceleyin

## API Endpoints

Backend aşağıdaki endpoint'leri sağlar:

- `GET /` - Sağlık kontrolü
- `GET /health` - Model durumu ile sağlık kontrolü
- `POST /process` - Görüntü işleme

### POST /process

**Request:**
- `file`: Görüntü dosyası (multipart/form-data)
- `prompt`: Metin prompt (form data)
- `box_threshold`: Kutu eşiği (form data, varsayılan: 0.35)
- `text_threshold`: Metin eşiği (form data, varsayılan: 0.25)
- `multimask`: Çoklu maske (form data, boolean, varsayılan: false)
- `max_boxes`: Maksimum kutu sayısı (form data, opsiyonel)

**Response:**
```json
{
  "success": true,
  "detections": 2,
  "original_image": "data:image/jpeg;base64,...",
  "boxes_image": "data:image/jpeg;base64,...",
  "masks_image": "data:image/jpeg;base64,...",
  "results": [
    {
      "index": 0,
      "phrase": "cat",
      "confidence": 0.91,
      "box": [0.5, 0.5, 0.2, 0.3],
      "mask_score": 0.98
    }
  ],
  "masks": [...]
}
```

## Sorun Giderme

### Backend Başlamıyor

- Backend bağımlılıklarını kontrol edin: `pip install -r backend/requirements.txt`
- Port 8000'in kullanılabilir olduğundan emin olun
- Modellerin yüklü olduğunu kontrol edin

### Frontend Backend'e Bağlanamıyor

- Backend'in çalıştığından emin olun (`http://localhost:8000/health`)
- CORS ayarlarını kontrol edin (backend/app.py)
- Tarayıcı konsolunda hata mesajlarını kontrol edin

### Modeller Yüklenmiyor

- Checkpoint dosyalarının doğru konumda olduğunu kontrol edin
- Backend loglarını inceleyin
- GPU/CPU uyumluluğunu kontrol edin

## Gelişmiş Kullanım

### Farklı Port Kullanma

Backend'i farklı bir portta çalıştırmak için:

```bash
cd backend
uvicorn app:app --host 0.0.0.0 --port 8080
```

Frontend'deki `script.js` dosyasındaki `API_URL`'yi güncelleyin.

### Production Deployment

Production için:
- CORS ayarlarını sınırlandırın
- HTTPS kullanın
- Rate limiting ekleyin
- Görüntü boyutu sınırlamaları ekleyin

## Notlar

- İlk model yüklemesi biraz zaman alabilir
- Büyük görüntüler işlem süresini artırabilir
- GPU kullanımı önemli ölçüde hızlandırır


