# Stage 2 – Checkpoint Hazırlığı

Bu belge, Grounding DINO + SAM 2 entegrasyonu için gerekli olan ön-eğitimli ağırlıkların (Stage 2) nasıl indirileceğini ve konumlandırılacağını özetler.

## İndirilecek Dosyalar
| Bileşen | Önerilen Checkpoint | Hedef Yol |
| --- | --- | --- |
| Grounding DINO | `groundingdino_swint_ogc.pth` | `GroundingDINO/weights/groundingdino_swint_ogc.pth` |
| SAM 2 | `sam2_hiera_large.pt` | `sam2/checkpoints/sam2_hiera_large.pt` |

> Not: Dilerseniz SAM 2’nin small/tiny sürümlerini de aynı klasörde tutabilirsiniz; kod tarafında yolunu belirtmeniz yeterli.

## Otomatik İndirme Betiği
Kök dizinde `scripts/download_stage2_assets.py` betiği bulunuyor. Betik, klasörleri otomatik oluşturur ve ağırlıkları ilgili URL’lerden indirir.

### Kullanım
```bash
python scripts/download_stage2_assets.py
```

- Yalnızca belirli bir dosyayı indirmek isterseniz:
  ```bash
  python scripts/download_stage2_assets.py --only sam2_hiera_large.pt
  ```
- Mevcut dosyaları tekrar indirmek için `--overwrite` parametresini ekleyin.
- Sadece dosya varlığını/doğruluğunu kontrol etmek için `--verify-only` kullanabilirsiniz.

### Grounding DINO İndirme Seçenekleri
Grounding DINO checkpoint'i için iki seçenek mevcuttur:

1. **GitHub Releases** (Önerilen - en güvenilir):
   - Link: https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
   - Bu link doğrudan çalışır, ek yetkilendirme gerektirmez.

2. **Hugging Face** (Alternatif):
   - Link: https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth
   - Eğer bu linki kullanmak isterseniz, Hugging Face hesabınızda oturum açmış olmanız gerekebilir.

### SAM 2 Checkpointleri
Meta’nın SAM 2 ağırlıkları bazı ağlarda doğrudan indirilemeyebilir (403 dönebilir). Böyle bir durumda:
1. Tarayıcıdan https://dl.fbaipublicfiles.com/sam2/checkpoints/sam2_hiera_large.pt adresini açıp dosyayı manuel indirin.
2. Dosyayı `sam2/checkpoints/` klasörüne taşıyın.
3. Betiği `--verify-only` ile çalıştırıp dosyanın görüldüğünden emin olun.

## Git LFS Notu
SAM 2 deposu büyük dosyalar için Git LFS kullanıyor. Eğer `sam2/checkpoints/` içinde başka dosyalarla çalışacaksanız aşağıdaki komutları (repo kökünde) yürütün:
```bash
git lfs install
git lfs pull --include="checkpoints/*"
```

## Sonraki Adım
Her iki ağırlık da ilgili klasörlere yerleştirildiğinde, Stage 3’te Python betiğiyle entegrasyonu test etmeye hazırsınız. Kullandığınız betikteki yol tanımlarını bu klasör yapısına göre güncelleyebilirsiniz:
```python
gd_model = load_model(
    "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
    "GroundingDINO/weights/groundingdino_swint_ogc.pth"
)
sam2_model = build_sam2(
    "sam2/configs/sam2_hiera_l.yaml",
    "sam2/checkpoints/sam2_hiera_large.pt",
    device="cuda"
)
```

Bu yönergeleri tamamladığınızda Stage 2’deki eksikler giderilmiş olacaktır. Sorun yaşarsanız betiğin hata mesajlarını ve HTTP durum kodunu paylaşmanız yeterli.

