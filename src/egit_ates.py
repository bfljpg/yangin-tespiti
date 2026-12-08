# -*- coding: utf-8 -*-
"""
Ateş/duman modeli eğitimi (YOLOv10n, D-Fire). Colab'a tek başına gider: config.py gerekmez.

Kullanım (Colab; notebooks/egitim_ates_colab.ipynb):
    python egit_ates.py --zip D-Fire.zip --taban yolov10n.pt --cikti <Drive klasörü>
    python egit_ates.py ... --devam          # oturum kesildiyse kaldığı yerden

Yalnız arşivin train/ bölümü kullanılır (%90 eğitim, %10 doğrulama, tohumlu).
test/ bölümü ölçüm içindir (ates_veri.py + eval.py --hedef ates), eğitime girmez.
Çıktı: <cikti>/ates*/ (Ultralytics grafikleri, results.csv) ve <cikti>/yolov10n_ates.pt
"""
import argparse
import random
import shutil
import sys
import zipfile
from pathlib import Path

SINIFLAR = {0: "duman", 1: "ates"}     # D-Fire numaraları: 0 = smoke, 1 = fire
GORUNTU_BOYUTU = 640                   # config.ATES_GORUNTU_BOYUTU ile aynı olmalı
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")


def listeleri_yaz(kok: Path, val_orani=0.1, tohum=0) -> Path:
    """kok/train/images görüntülerini tohumlu karıştırıp train.txt / val.txt yazar,
    Ultralytics veri tanımının (data.yaml) yolunu döner. Dosyalar taşınmaz."""
    resimler = sorted(p for p in (kok / "train" / "images").iterdir()
                      if p.suffix.lower() in UZANTILAR)
    random.Random(tohum).shuffle(resimler)
    n_val = int(len(resimler) * val_orani)
    for ad, liste in (("val", resimler[:n_val]), ("train", resimler[n_val:])):
        (kok / f"{ad}.txt").write_text("".join(f"{p.resolve().as_posix()}\n" for p in liste),
                                       encoding="utf-8")
    yaml = kok / "data.yaml"
    satirlar = [f"path: {kok.resolve().as_posix()}", "train: train.txt", "val: val.txt", "names:"]
    satirlar += [f"  {i}: {ad}" for i, ad in SINIFLAR.items()]
    yaml.write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    return yaml


def main():
    ap = argparse.ArgumentParser(description="D-Fire ile ateş modeli eğitimi")
    ap.add_argument("--zip", required=True, type=Path, help="D-Fire.zip")
    ap.add_argument("--taban", required=True, type=Path, help="yolov10n.pt (indirilmez)")
    ap.add_argument("--cikti", required=True, type=Path, help="eğitim çıktısı klasörü (Drive)")
    ap.add_argument("--veri", type=Path, default=Path("dfire_veri"), help="arşivin açılacağı yer")
    ap.add_argument("--epok", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--devam", action="store_true", help="son last.pt'den sürdür")
    args = ap.parse_args()

    for yol in (args.zip, args.taban):
        if not yol.exists():
            print(f"[HATA] Dosya yok: {yol}")
            return 1

    # Yarım kalan bir açma işlemi tekrar edilsin diye bitince işaret dosyası yazılır
    isaret = args.veri / "acildi.txt"
    if not isaret.exists():
        print(f"[BİLGİ] {args.zip.name} içinden train/ açılıyor...")
        with zipfile.ZipFile(args.zip) as z:
            for ad in z.namelist():
                if ad.startswith("train/"):
                    z.extract(ad, args.veri)
        isaret.write_text("tamam\n", encoding="utf-8")
    yaml = listeleri_yaz(args.veri)

    from ultralytics import YOLO
    if args.devam:
        sonlar = sorted(args.cikti.glob("ates*/weights/last.pt"), key=lambda p: p.stat().st_mtime)
        if not sonlar:
            print(f"[HATA] Sürdürülecek last.pt yok: {args.cikti}")
            return 1
        model = YOLO(str(sonlar[-1]))
        model.train(resume=True)
    else:
        model = YOLO(str(args.taban))
        model.train(data=str(yaml.resolve()), epochs=args.epok, batch=args.batch,
                    imgsz=GORUNTU_BOYUTU, patience=15, project=str(args.cikti.resolve()),
                    name="ates")

    hedef = args.cikti / "yolov10n_ates.pt"
    shutil.copy2(model.trainer.best, hedef)
    print(f"[TAMAM] En iyi ağırlık: {hedef}  (yereldeki models/ klasörüne koyun)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
