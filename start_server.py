#!/usr/bin/env python
"""
Web arayüzü için backend sunucusunu başlatır.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"

if __name__ == "__main__":
    print("🚀 Grounding DINO + SAM 2 Web Arayüzü başlatılıyor...")
    print(f"📁 Backend dizini: {BACKEND_DIR}")
    print("🌐 Backend: http://localhost:8000")
    print("🖥️  Frontend: frontend/index.html dosyasını tarayıcıda açın")
    print("\n⚠️  Backend başlatılıyor... (Ctrl+C ile durdurun)\n")
    
    try:
        subprocess.run(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
            cwd=BACKEND_DIR,
            check=True,
        )
    except KeyboardInterrupt:
        print("\n\n👋 Sunucu durduruldu.")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        print("\n💡 Çözüm:")
        print("   1. Backend bağımlılıklarını yükleyin: pip install -r backend/requirements.txt")
        print("   2. Modellerin yüklü olduğundan emin olun (Stage 2)")
        sys.exit(1)


