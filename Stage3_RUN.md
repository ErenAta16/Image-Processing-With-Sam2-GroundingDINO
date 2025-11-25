# Stage 3 – Grounding DINO + SAM 2 Çalıştırma

Bu aşamada model ağırlıkları hazır (bkz. Stage2_SETUP.md). Şimdi tek bir komutla Grounding DINO’dan gelen kutuları SAM 2 ile maskeleyecek demo betiğini çalıştıracağız.

## Betik
- Konum: `scripts/run_grounded_sam2.py`
- Amaç: Görüntü + metin prompt’u alıp kutu + maske çıkarmak, sonuçları `runs/grounded_sam2/` altına kaydetmek.

## Örnek Kullanım
```bash
python scripts/run_grounded_sam2.py \
  --image samples/cat_dog.jpg \
  --prompt "cat . dog ." \
  --output-dir runs/grounded_sam2/catdog_run
```

## Parametreler
| Parametre | Açıklama | Varsayılan |
| --- | --- | --- |
| `--image` | Girdi görüntü yolu | (gerekli) |
| `--prompt` | Grounding DINO metin prompt’u (nokta ile bitirin) | (gerekli) |
| `--output-dir` | Sonuçların kaydedileceği klasör | `runs/grounded_sam2/` |
| `--box-threshold` | Grounding DINO kutu skor eşiği | `0.35` |
| `--text-threshold` | Grounding DINO metin eşiği | `0.25` |
| `--device` | `cuda` / `cpu` seçiminde zorlamak için | otomatik |
| `--multimask` | SAM 2’nin her kutu için çoklu maske döndürmesi | kapalı |
| `--max-boxes` | Kutuları üst sayıyla sınırlamak isterseniz | sınırsız |

## Çıktılar
Betik belirtilen klasörde şu dosyaları üretir:
- `boxes.jpg`: Grounding DINO kutuları ve etiketleri.
- `masks.jpg`: SAM 2 maskelerinin görüntüye bindirilmiş hali.
- `mask_XX.png`: Her maskenin 0-255 yoğunluklu hali.
- `result.json`: Kutular, skorlar, prompt etiketleri ve dosya adlarının özeti.

## Önkoşullar
- `pip install -e GroundingDINO`, `pip install -e sam2`
- `pycocotools`, `opencv-python`, `torch`, `numpy`
- Stage 2’de indirilen checkpoint dosyaları:
  - `GroundingDINO/weights/groundingdino_swint_ogc.pth`
  - `sam2/checkpoints/sam2_hiera_large.pt`

## Sorun Giderme
- **`ModuleNotFoundError: pycocotools`** → `pip install pycocotools`
- **Boş kutu çıktısı** → `--box-threshold` ve `--text-threshold` değerlerini düşürmeyi veya prompt’u değiştirmeyi deneyin.
- **SAM 2 maskesi üretilmiyor** → Kutuların gerçekten bulunduğunu doğrulayın; `--multimask` seçeneği belirsiz nesnelerde daha iyi sonuç verebilir.

Bu adımları tamamladığınızda Grounding DINO + SAM 2 hattının tek görüntü üzerinde çalıştığını doğrulamış olursunuz. Bir sonraki aşamada isterseniz video/takip senaryosuna geçebiliriz.


