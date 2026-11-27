# -*- coding: utf-8 -*-
"""
Colab/Kaggle'da eğitim için tek bir zip hazırlar.

Kullanım (proje kökünden):
    python src/paketle.py

İçerik (colab_paket.zip):
    src/config.py, src/train.py      eğitim kodu (yereldekiyle aynı)
    models/yolov10n.pt               taban ağırlık
    data/egitim/images|labels/...    veri_hazirla.py --egitim ve coco çıktısı
    data/acik/kaynak.csv             her eğitim görüntüsünün orijinal kaynağı ve lisansı

Test seti (data/acik/test_seti) pakete GİRMEZ; değerlendirme bu bilgisayarda yapılır.
LİSANS: Paket ExDark görüntüleri içerir; yeniden dağıtılamaz. Drive/Kaggle'a sadece
size özel (private) olarak yükleyin, paylaşmayın.
"""
import sys
import zipfile

import config

PAKET = config.KOK / "colab_paket.zip"


def main():
    egitim = config.EGITIM_KLASORU
    dosyalar = [config.KOK / "src" / "config.py", config.KOK / "src" / "train.py",
                config.MODEL_KLASORU / config.EGITIM_TABAN_MODEL,
                config.KOK / "data" / "acik" / "kaynak.csv",
                egitim / "classes.txt"]   # 80 COCO sınıfı; train.py bunu okur
    for alt in ("images", "labels"):
        dosyalar += sorted(p for p in (egitim / alt).rglob("*") if p.is_file())

    eksik = [p for p in dosyalar[:3] + [egitim / "classes.txt"] if not p.exists()]
    n_resim = sum(1 for p in dosyalar if p.suffix == ".jpg")
    if eksik or n_resim == 0:
        print("[HATA] Paket için eksik var:",
              ", ".join(str(p.relative_to(config.KOK)) for p in eksik) or "eğitim görüntüsü yok")
        return 1

    # JPEG zaten sıkıştırılmış: STORED hızlıdır; metinler sıkıştırılır
    with zipfile.ZipFile(PAKET, "w") as z:
        for p in dosyalar:
            if p.exists():
                tur = zipfile.ZIP_STORED if p.suffix == ".jpg" else zipfile.ZIP_DEFLATED
                z.write(p, p.relative_to(config.KOK).as_posix(), compress_type=tur)

    for bolum in ("train", "val"):
        n = sum(1 for _ in (egitim / "images" / bolum).glob("*.jpg"))
        setler = {}
        for p in (egitim / "images" / bolum).glob("*.jpg"):
            setler[p.name.split("_")[0]] = setler.get(p.name.split("_")[0], 0) + 1
        print(f"[BİLGİ] {bolum}: {n} görüntü {setler}")
    print(f"[TAMAM] {PAKET.name}: {PAKET.stat().st_size / 1e6:.0f} MB")
    print("  Google Drive'ınıza (Sürücüm) yükleyin, sonra notebooks/egitim_colab.ipynb'yi açın.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
