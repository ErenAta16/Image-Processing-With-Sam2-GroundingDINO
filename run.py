#!/usr/bin/env python
"""
Grounding DINO + SAM 2 - Tek Komutla Çalıştırma

Bu script tüm sistemi tek komutla çalıştırır:
- Checkpoint dosyalarını kontrol eder
- Eksikse indirmeyi önerir
- Grounding DINO + SAM 2 pipeline'ını çalıştırır
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Gerekli checkpoint dosyaları
REQUIRED_CHECKPOINTS = {
    "Grounding DINO": ROOT / "GroundingDINO" / "weights" / "groundingdino_swint_ogc.pth",
    "SAM 2": ROOT / "sam2" / "checkpoints" / "sam2_hiera_large.pt",
}


def check_checkpoints() -> tuple[bool, list[str]]:
    """Checkpoint dosyalarının varlığını kontrol et."""
    missing = []
    for name, path in REQUIRED_CHECKPOINTS.items():
        if not path.exists():
            missing.append(f"{name}: {path}")
    return len(missing) == 0, missing


def download_checkpoints() -> int:
    """Checkpoint dosyalarını indir."""
    script = ROOT / "scripts" / "download_stage2_assets.py"
    if not script.exists():
        print(f"[hata] İndirme scripti bulunamadı: {script}")
        return 1
    print("[bilgi] Checkpoint dosyaları indiriliyor...")
    result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
    return result.returncode


def run_demo(args: argparse.Namespace) -> int:
    """Demo scriptini çalıştır."""
    script = ROOT / "scripts" / "run_grounded_sam2.py"
    if not script.exists():
        print(f"[hata] Demo scripti bulunamadı: {script}")
        return 1

    cmd = [sys.executable, str(script)]
    cmd.extend(["--image", str(args.image)])
    cmd.extend(["--prompt", args.prompt])
    
    if args.output_dir:
        cmd.extend(["--output-dir", str(args.output_dir)])
    if args.box_threshold is not None:
        cmd.extend(["--box-threshold", str(args.box_threshold)])
    if args.text_threshold is not None:
        cmd.extend(["--text-threshold", str(args.text_threshold)])
    if args.device:
        cmd.extend(["--device", args.device])
    if args.multimask:
        cmd.append("--multimask")
    if args.max_boxes:
        cmd.extend(["--max-boxes", str(args.max_boxes)])

    print("[bilgi] Grounding DINO + SAM 2 pipeline çalıştırılıyor...")
    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grounding DINO + SAM 2 - Tek Komutla Çalıştırma",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnek kullanım:
  python run.py --image resim.jpg --prompt "cat . dog ."
  python run.py --image resim.jpg --prompt "person ." --auto-download
  python run.py --image resim.jpg --prompt "car ." --output-dir sonuclar/ --box-threshold 0.3
        """,
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Girdi görüntü dosyası yolu",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help='Metin prompt (örn: "cat . dog . person .")',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Çıktı klasörü (varsayılan: runs/grounded_sam2/)",
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=None,
        help="Grounding DINO kutu eşiği (varsayılan: 0.35)",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=None,
        help="Grounding DINO metin eşiği (varsayılan: 0.25)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Cihaz seçimi (varsayılan: otomatik, "cuda" veya "cpu")',
    )
    parser.add_argument(
        "--multimask",
        action="store_true",
        help="SAM 2 çoklu maske çıktısını etkinleştir",
    )
    parser.add_argument(
        "--max-boxes",
        type=int,
        default=None,
        help="Maksimum kutu sayısı",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Eksik checkpoint dosyalarını otomatik indir",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Checkpoint kontrolünü atla (hızlı çalıştırma için)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Girdi görüntüsünü kontrol et
    if not args.image.exists():
        print(f"[hata] Görüntü dosyası bulunamadı: {args.image}")
        return 1

    # Checkpoint kontrolü
    if not args.skip_check:
        all_present, missing = check_checkpoints()
        if not all_present:
            print("[uyarı] Eksik checkpoint dosyaları tespit edildi:")
            for item in missing:
                print(f"  - {item}")
            
            if args.auto_download:
                print("[bilgi] Otomatik indirme başlatılıyor...")
                if download_checkpoints() != 0:
                    print("[hata] Checkpoint indirme başarısız oldu")
                    return 1
                # Tekrar kontrol et
                all_present, missing = check_checkpoints()
                if not all_present:
                    print("[hata] Bazı checkpoint dosyaları hala eksik")
                    return 1
            else:
                print("[bilgi] İndirmek için --auto-download parametresini kullanın")
                print("[bilgi] Veya manuel olarak: python scripts/download_stage2_assets.py")
                return 1

    # Demo'yu çalıştır
    return run_demo(args)


if __name__ == "__main__":
    sys.exit(main())


