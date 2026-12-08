# -*- coding: utf-8 -*-
"""
Başka bilgisayara (ör. Ryzen 5 8645HS veya RTX 3050 dizüstü) taşımak için tek zip üretir.

Kullanım (proje kökünden):
    python src/dagit.py

Çıktı: dagitim/yangin-tespiti_<tarih>.zip
Hedef bilgisayarda: zip'i aç -> kur.cmd -> calistir.cmd --kamera-listele

İçerik: çalıştırma kodu, kur/çalıştır betikleri, requirements dosyaları, README, varsayılan
model (v4 .pt + hazır .onnx; DirectML'de tekrar dışa aktarım gerekmesin diye) ve yedek COCO modeli.
İçermez: veri setleri, runs/, eğitim kodu, .venv.

LİSANS: v4 ağırlıkları ExDark / ForestPersons (CC BY-NC-SA 4.0) gibi setlerle eğitildi.
Zip'i yalnızca kendi bilgisayarlarınıza kopyalayın, herkese açık paylaşmayın.
"""
import sys
import zipfile
from datetime import datetime

import config

KOK = config.KOK
KOD = ["config.py", "dedektor.py", "detect.py", "eval.py", "kiyas.py"]
KOK_DOSYALARI = ["kur.ps1", "kur.cmd", "calistir.cmd", "requirements-nvidia.txt",
                 "requirements-amd.txt", "requirements-cpu.txt", "README.md", "LICENSE"]
MODELLER = ["yolov10s_canli_960_v4.pt", "yolov10s_canli_960_v4.onnx",
            "yolov10n.pt", "yolov10n.onnx"]
# Varsa pakete girer (ateş modeli eğitilmeden de paket üretilebilsin)
OPSIYONEL_MODELLER = [config.ATES_MODEL_DOSYASI,
                      config.ATES_MODEL_DOSYASI.replace(".pt", ".onnx")]
DOKUMAN = ["docs/sonuclar.md", "docs/veri_setleri.md"]

NOT = """Bu paket TÜBİTAK 2209-A yer prototipidir.

Kurulum : kur.cmd           (GPU'yu kendisi algılar; ayrıntı README.md)
Deneme  : calistir.cmd --cihaz-bilgi
          calistir.cmd --test-mode --gosterme --max-kare 100
Canlı   : calistir.cmd --kamera-listele   sonra   calistir.cmd --kamera 1
Karşılaştırma: .venv\\Scripts\\python.exe src\\kiyas.py

LİSANS NOTU: models\\yolov10s_canli_960_v4.* ExDark ve ForestPersons (CC BY-NC-SA 4.0)
dahil setlerle eğitildi. Bu zip'i herkese açık yerde paylaşmayın.
"""


def main():
    eksik = []
    girdiler = []   # (diskteki yol, zip içindeki ad)
    for ad in KOD:
        girdiler.append((KOK / "src" / ad, f"src/{ad}"))
    for ad in KOK_DOSYALARI:
        girdiler.append((KOK / ad, ad))
    for ad in MODELLER:
        girdiler.append((config.MODEL_KLASORU / ad, f"models/{ad}"))
    for ad in DOKUMAN:
        girdiler.append((KOK / ad, ad))
    for yol, _ in girdiler:
        if not yol.exists():
            eksik.append(str(yol))
    if eksik:
        print("[HATA] Pakete girecek dosyalar eksik:\n  " + "\n  ".join(eksik))
        return 1
    girdiler += [(config.MODEL_KLASORU / ad, f"models/{ad}") for ad in OPSIYONEL_MODELLER
                 if (config.MODEL_KLASORU / ad).exists()]

    cikti = KOK / "dagitim"
    cikti.mkdir(exist_ok=True)
    zip_yolu = cikti / f"yangin-tespiti_{datetime.now():%Y%m%d}.zip"
    with zipfile.ZipFile(zip_yolu, "w", zipfile.ZIP_DEFLATED) as z:
        for yol, ad in girdiler:
            z.write(yol, ad)
        z.writestr("runs/.gitkeep", "")           # ölçüm çıktıları buraya yazılır
        z.writestr("PAKET_NOTU.txt", NOT)
    mb = zip_yolu.stat().st_size / 1e6
    print(f"[BİLGİ] Paket hazır: {zip_yolu} ({mb:.0f} MB, {len(girdiler) + 2} dosya)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
