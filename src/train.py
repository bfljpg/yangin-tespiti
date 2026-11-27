# -*- coding: utf-8 -*-
"""
Kendi verimizle ince ayar (fine-tune) eğitimi.

Kullanım (proje kökünden):
    python src/train.py
    python src/train.py --epok 30 --cihaz cpu

Veri yapısı (YOLO formatı):
    data/egitim/images/train/*.jpg   data/egitim/labels/train/*.txt
    data/egitim/images/val/*.jpg     data/egitim/labels/val/*.txt
    Sınıf numaraları: data/egitim/classes.txt varsa o, yoksa config.ETIKET_SINIF_ADLARI.

Önemli: eval.py'nin test seti (data/test_seti) eğitimde KULLANILMAZ; aynı
görüntüyü hem eğitim hem test için kullanmak başarıyı şişirir.

Çıktı: runs/egitim/<zaman>/ (Ultralytics grafikleri, results.csv, weights/)
       en iyi ağırlık -> models/<EGITIM_CIKTI_MODEL>
Yeni modeli kullanmak için config.MODEL_DOSYASI = EGITIM_CIKTI_MODEL yapın.

Not: Ultralytics/PyTorch Windows'ta AMD GPU ile eğitim yapamaz (DirectML sadece
çıkarım için). NVIDIA yoksa eğitim CPU'da çalışır ve yavaştır.
"""
import argparse
import shutil
import sys
from datetime import datetime

import config


def goruntu_say(klasor):
    if not klasor.exists():
        return 0
    return sum(1 for p in klasor.iterdir() if p.suffix.lower() in config.GORUNTU_UZANTILARI)


def main():
    ap = argparse.ArgumentParser(description="YOLOv10 ince ayar eğitimi")
    ap.add_argument("--epok", type=int, default=config.EPOK)
    ap.add_argument("--batch", type=int, default=config.BATCH)
    ap.add_argument("--cihaz", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--oran", type=float, default=1.0,
                    help="eğitim verisinin kullanılacak oranı; <1 ise sadece hattı denemek içindir "
                         "ve sonuç models/ altına kopyalanmaz")
    args = ap.parse_args()

    kok = config.EGITIM_KLASORU
    n_train = goruntu_say(kok / "images" / "train")
    n_val = goruntu_say(kok / "images" / "val")
    if n_train == 0 or n_val == 0:
        print(f"[BİLGİ] Eğitim verisi yok veya eksik: train={n_train}, val={n_val} görüntü.\n"
              f"  Beklenen yapı: {kok}\\images\\train, images\\val, labels\\train, labels\\val")
        return 0

    taban = config.MODEL_KLASORU / config.EGITIM_TABAN_MODEL
    if not taban.exists():
        print(f"[HATA] Taban model yok: {taban}")
        return 1

    classes = kok / "classes.txt"
    if classes.exists():
        adlar = [s.strip() for s in classes.read_text(encoding="utf-8").splitlines() if s.strip()]
    else:
        adlar = list(config.ETIKET_SINIF_ADLARI)

    # Ultralytics için veri tanım dosyası (her seferinde yeniden üretilir)
    yaml_yolu = kok / "veri.yaml"
    satirlar = [f"path: {kok.as_posix()}", "train: images/train", "val: images/val", "names:"]
    satirlar += [f"  {i}: {ad}" for i, ad in enumerate(adlar)]
    yaml_yolu.write_text("\n".join(satirlar) + "\n", encoding="utf-8")

    import torch
    from ultralytics import YOLO
    if args.cihaz == "cpu" or (args.cihaz == "auto" and not torch.cuda.is_available()):
        cihaz = "cpu"
    else:
        cihaz = 0
    print(f"[BİLGİ] Eğitim cihazı: {'CPU' if cihaz == 'cpu' else torch.cuda.get_device_name(0)}")
    print(f"[BİLGİ] train={n_train}, val={n_val} görüntü, sınıflar={adlar}")

    isim = datetime.now().strftime("%Y%m%d_%H%M%S")
    model = YOLO(str(taban))
    model.train(
        data=str(yaml_yolu), epochs=args.epok, batch=args.batch, imgsz=config.GORUNTU_BOYUTU,
        patience=config.SABIR, device=cihaz, workers=config.EGITIM_WORKERS,
        project=str(config.RUNS_KLASORU / "egitim"), name=isim, exist_ok=False,
        fraction=args.oran,
    )

    en_iyi = config.RUNS_KLASORU / "egitim" / isim / "weights" / "best.pt"
    if args.oran < 1.0:
        print(f"[BİLGİ] Deneme koşusu (--oran {args.oran}); ağırlık models/ altına kopyalanmadı.")
    elif en_iyi.exists():
        hedef = config.MODEL_KLASORU / config.EGITIM_CIKTI_MODEL
        shutil.copy2(en_iyi, hedef)
        print(f"[BİLGİ] En iyi ağırlık kopyalandı: {hedef}")
        print(f"[BİLGİ] Kullanmak için config.MODEL_DOSYASI = \"{config.EGITIM_CIKTI_MODEL}\"")
    else:
        print("[UYARI] best.pt bulunamadı; eğitim çıktısını kontrol edin.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
