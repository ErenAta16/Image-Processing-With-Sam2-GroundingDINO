#!/usr/bin/env python
"""
Frontend için basit HTTP sunucusu başlatır.
"""

import http.server
import socketserver
import webbrowser
from pathlib import Path

PORT = 8080
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

if __name__ == "__main__":
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        url = f"http://localhost:{PORT}"
        print(f"🌐 Frontend sunucusu başlatıldı!")
        print(f"📂 Dizin: {FRONTEND_DIR}")
        print(f"🔗 URL: {url}")
        print(f"\n⚠️  Sunucuyu durdurmak için Ctrl+C kullanın\n")
        
        # Tarayıcıyı otomatik aç
        try:
            webbrowser.open(url)
            print("✅ Tarayıcı otomatik olarak açıldı")
        except:
            print(f"⚠️  Tarayıcı otomatik açılamadı. Lütfen manuel olarak {url} adresine gidin")
        
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\n👋 Frontend sunucusu durduruldu.")


