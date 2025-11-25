# Grounding DINO + SAM 2 - Tek Komutla Çalıştırma

Bu proje, Grounding DINO ve SAM 2 modellerini birleştirerek metin komutlarıyla nesne tespiti ve segmentasyonu yapmanızı sağlar.

## Hızlı Başlangıç

### Tek Komutla Çalıştırma

```bash
python run.py --image resim.jpg --prompt "cat . dog ."
```

Bu komut:
1. ✅ Checkpoint dosyalarının varlığını kontrol eder
2. ✅ Eksikse uyarır (veya `--auto-download` ile otomatik indirir)
3. ✅ Grounding DINO ile nesneleri tespit eder
4. ✅ SAM 2 ile piksel-perfekt maskeler oluşturur
5. ✅ Sonuçları `runs/grounded_sam2/` klasörüne kaydeder

## Kullanım

### Temel Kullanım

```bash
python run.py --image path/to/image.jpg --prompt "cat . person ."
```

### Otomatik İndirme ile

Eğer checkpoint dosyaları eksikse, otomatik olarak indirmek için:

```bash
python run.py --image resim.jpg --prompt "dog ." --auto-download
```

### Özelleştirilmiş Parametreler

```bash
python run.py \
  --image resim.jpg \
  --prompt "car . person . bicycle ." \
  --output-dir sonuclar/ \
  --box-threshold 0.3 \
  --text-threshold 0.2 \
  --multimask \
  --max-boxes 10
```

## Parametreler

| Parametre | Açıklama | Varsayılan |
|-----------|----------|------------|
| `--image` | Girdi görüntü dosyası yolu | **(gerekli)** |
| `--prompt` | Metin prompt (nokta ile ayırın) | **(gerekli)** |
| `--output-dir` | Çıktı klasörü | `runs/grounded_sam2/` |
| `--box-threshold` | Grounding DINO kutu eşiği | `0.35` |
| `--text-threshold` | Grounding DINO metin eşiği | `0.25` |
| `--device` | Cihaz (`cuda` veya `cpu`) | Otomatik |
| `--multimask` | SAM 2 çoklu maske çıktısı | Kapalı |
| `--max-boxes` | Maksimum kutu sayısı | Sınırsız |
| `--auto-download` | Eksik checkpoint'leri otomatik indir | Kapalı |
| `--skip-check` | Checkpoint kontrolünü atla | Kapalı |

## Çıktılar

Script çalıştıktan sonra belirtilen çıktı klasöründe şu dosyalar oluşur:

- **`boxes.jpg`**: Grounding DINO tarafından tespit edilen kutular ve etiketler
- **`masks.jpg`**: SAM 2 maskelerinin görüntüye bindirilmiş hali
- **`mask_00.png`, `mask_01.png`, ...**: Her maskenin ayrı PNG dosyası
- **`result.json`**: Tüm sonuçların JSON formatında özeti

## Örnekler

### Tek Nesne

```bash
python run.py --image kedi.jpg --prompt "cat ."
```

### Çoklu Nesne

```bash
python run.py --image sokak.jpg --prompt "person . car . bicycle ."
```

### Düşük Eşik Değerleri (Daha Fazla Tespit)

```bash
python run.py --image resim.jpg --prompt "object ." --box-threshold 0.2 --text-threshold 0.15
```

### Çoklu Maske Çıktısı

```bash
python run.py --image resim.jpg --prompt "person ." --multimask
```

## Sorun Giderme

### Checkpoint Dosyaları Eksik

Eğer checkpoint dosyaları eksikse:

```bash
# Otomatik indirme
python run.py --image resim.jpg --prompt "cat ." --auto-download

# Veya manuel indirme
python scripts/download_stage2_assets.py
```

### Modül Bulunamadı Hatası

Gerekli paketleri yükleyin:

```bash
pip install -e GroundingDINO
pip install -e sam2
pip install pycocotools opencv-python torch numpy
```

### GPU Kullanımı

CUDA yüklüyse otomatik olarak GPU kullanılır. CPU'ya zorlamak için:

```bash
python run.py --image resim.jpg --prompt "cat ." --device cpu
```

## Gelişmiş Kullanım

Detaylı parametreler ve alternatif scriptler için:

- **Stage 2 Setup**: `Stage2_SETUP.md` - Checkpoint indirme detayları
- **Stage 3 Run**: `Stage3_RUN.md` - Demo script detayları
- **Manuel Script**: `scripts/run_grounded_sam2.py` - Doğrudan demo scripti

## Notlar

- Prompt'ları nokta (`.`) ile ayırmayı unutmayın: `"cat . dog ."`
- Daha iyi sonuçlar için spesifik prompt'lar kullanın: `"black cat sitting on sofa"` yerine `"cat ."`
- `--multimask` seçeneği belirsiz nesnelerde daha iyi sonuç verebilir
- Büyük görüntülerde işlem süresi artabilir


