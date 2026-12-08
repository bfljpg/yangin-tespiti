# -*- coding: utf-8 -*-
"""
Cihaz karşılaştırması: aynı karelerle CPU, DirectML (AMD/Intel GPU) ve varsa CUDA (NVIDIA)
çıkarım süresini ölçer. Sonuç rapora girecek cihaz karşılaştırmasıdır.

Kullanım (proje kökünden):
    python src/kiyas.py                          # sentetik kareler, 100 kare/cihaz
    python src/kiyas.py --video yol/video.mp4    # gerçek görüntüyle (önerilir)
    python src/kiyas.py --kamera 1               # kameradan 100 kare alıp hepsine aynısını verir
    python src/kiyas.py --cihazlar cpu,dml --kare 200

Çıktılar runs/kiyas_<zaman>/ altında:
    detay.csv    : cihaz, kare_no, cikarim_ms, tespit_sayisi
    ozet.csv     : cihaz başına ortalama/medyan/p95 çıkarım ms, çıkarımdan hesaplanan FPS
    ozet.txt     : aynısı okunur biçimde
    ayarlar.json : config + her cihazın gerçek arka ucu ve varsa yedeğe düşme nedeni

Dürüstlük notları:
  - Kareler bir kez okunup bellekte tutulur; her cihaz birebir aynı karelerle ölçülür.
  - Sentetik karede canlı yoktur; süreler sadece "tespitsiz" durumu yansıtır. Gerçek
    ölçüm için --video veya --kamera kullanın.
  - PyTorch (CPU/CUDA) ve ONNX (DirectML) yolları kutuları birebir aynı üretmez;
    bu yüzden tespit_sayisi sütunu da yazılır.
  - FPS burada yalnız çıkarım süresinden (1000/ms) hesaplanır, kamera/ekran süresini içermez.
"""
import argparse
import csv
import json
import statistics
import sys
from datetime import datetime

import cv2
import numpy as np

import config


def kareleri_topla(args):
    """Ölçümde kullanılacak kareleri belleğe alır; (kareler, kaynak_adı) döner."""
    n = args.kare
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı: {args.video}")
        kaynak = f"video:{args.video}"
    elif args.kamera is not None:
        from detect import kamera_ac
        cap = kamera_ac(args.kamera)
        kaynak = f"kamera:{args.kamera}"
    else:
        rng = np.random.default_rng(0)
        w, h = config.KAMERA_GENISLIK, config.KAMERA_YUKSEKLIK
        kareler = [rng.integers(0, 60, (h, w, 3), dtype=np.uint8) for _ in range(n)]
        return kareler, "sentetik"
    kareler = []
    while len(kareler) < n:
        ok, kare = cap.read()
        if not ok or kare is None:
            break
        kareler.append(kare)
    cap.release()
    if not kareler:
        raise RuntimeError("Kaynaktan hiç kare okunamadı.")
    if len(kareler) < n:
        print(f"[UYARI] İstenen {n} kare yerine {len(kareler)} kare okunabildi.")
    return kareler, kaynak


def main():
    ap = argparse.ArgumentParser(description="CPU / DirectML / CUDA çıkarım süresi karşılaştırması")
    ap.add_argument("--cihazlar", help="virgülle ayrılmış: cpu,dml,cuda (varsayılan: bulunanların hepsi)")
    ap.add_argument("--kare", type=int, default=100, help="cihaz başına ölçülecek kare sayısı")
    ap.add_argument("--video", help="kare kaynağı olarak video dosyası")
    ap.add_argument("--kamera", type=int, help="kare kaynağı olarak kamera indeksi")
    ap.add_argument("--model", help="models/ altındaki ağırlık (varsayılan config.MODEL_DOSYASI)")
    ap.add_argument("--imgsz", type=int, help="model giriş boyutu (varsayılan config.GORUNTU_BOYUTU)")
    ap.add_argument("--gpu-id", type=int, help="birden çok GPU varsa hangisi (varsayılan config.GPU_ID)")
    args = ap.parse_args()
    if args.imgsz:
        config.GORUNTU_BOYUTU = args.imgsz
    if args.gpu_id is not None:
        config.GPU_ID = args.gpu_id

    from dedektor import Dedektor, mevcut_cihazlar
    mevcut = mevcut_cihazlar()
    istenen = args.cihazlar.split(",") if args.cihazlar else mevcut
    cihazlar = []
    for c in istenen:
        c = c.strip().lower()
        if c in mevcut:
            cihazlar.append(c)
        else:
            print(f"[UYARI] '{c}' bu makinede kullanılamıyor, atlandı (bulunanlar: {mevcut}). "
                  "Ayrıntı: python src/detect.py --cihaz-bilgi")
    if not cihazlar:
        print("[HATA] Ölçülecek cihaz yok.")
        return 1

    try:
        kareler, kaynak = kareleri_topla(args)
    except RuntimeError as e:
        print(f"[HATA] {e}")
        return 1
    print(f"[BİLGİ] Kaynak: {kaynak}, {len(kareler)} kare, cihazlar: {cihazlar}")

    zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
    kosu = config.RUNS_KLASORU / f"kiyas_{zaman}"
    kosu.mkdir(parents=True, exist_ok=True)

    detay_f = open(kosu / "detay.csv", "w", newline="", encoding="utf-8")
    detay = csv.writer(detay_f)
    detay.writerow(["cihaz", "kare_no", "cikarim_ms", "tespit_sayisi"])
    ozet_satirlari, bilgiler = [], {}

    for c in cihazlar:
        print(f"\n--- {c} ---")
        try:
            d = Dedektor(cihaz=c, model_dosyasi=args.model)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"[HATA] {c}: {e}")
            continue
        if d.dusme_notu:
            print(f"[UYARI] {c} istendi ama yedek kullanıldı: {d.dusme_notu}; bu satır işaretlenecek.")
        d.isinma()
        sureler, sayilar = [], []
        for i, kare in enumerate(kareler):
            tespitler, ms = d.infer(kare)
            sureler.append(ms)
            sayilar.append(len(tespitler))
            detay.writerow([c, i, f"{ms:.2f}", len(tespitler)])
        sirali = sorted(sureler)
        p95 = sirali[min(len(sirali) - 1, int(0.95 * len(sirali)))]
        ort = statistics.mean(sureler)
        ozet_satirlari.append({
            "istenen_cihaz": c, "gercek_cihaz": d.cihaz_aciklama, "arka_uc": d.arka_uc,
            "yedege_dusme": d.dusme_notu, "kare": len(sureler),
            "ort_ms": f"{ort:.2f}", "medyan_ms": f"{statistics.median(sureler):.2f}",
            "p95_ms": f"{p95:.2f}", "fps_cikarimdan": f"{1000.0 / ort:.1f}",
            "ort_tespit_sayisi": f"{statistics.mean(sayilar):.2f}",
        })
        bilgiler[c] = d.bilgi()
        print(f"[BİLGİ] {c}: ort {ort:.1f} ms, medyan {statistics.median(sureler):.1f} ms")
        del d   # bir sonraki cihazdan önce belleği bırak
    detay_f.close()

    if not ozet_satirlari:
        print("[HATA] Hiçbir cihaz ölçülemedi.")
        return 1

    with open(kosu / "ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ozet_satirlari[0]))
        w.writeheader()
        w.writerows(ozet_satirlari)

    ayarlar = {k: (str(v) if hasattr(v, "anchor") else v)
               for k, v in vars(config).items() if k.isupper()}
    ayarlar.update(kaynak=kaynak, baslangic=zaman, cihazlar=bilgiler,
                   python=sys.version.split()[0], opencv=cv2.__version__)
    (kosu / "ayarlar.json").write_text(json.dumps(ayarlar, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    satirlar = [f"Kaynak: {kaynak} | kare/cihaz: {len(kareler)} | model: {config.MODEL_DOSYASI} "
                f"| imgsz: {config.GORUNTU_BOYUTU}", ""]
    for o in ozet_satirlari:
        satirlar.append(f"{o['istenen_cihaz']:5s} -> {o['gercek_cihaz']} ({o['arka_uc']})")
        satirlar.append(f"        ort {o['ort_ms']} ms | medyan {o['medyan_ms']} ms | "
                        f"p95 {o['p95_ms']} ms | ~{o['fps_cikarimdan']} FPS (yalnız çıkarım) | "
                        f"ort. tespit {o['ort_tespit_sayisi']}")
        if o["yedege_dusme"]:
            satirlar.append(f"        UYARI: {o['yedege_dusme']}")
    if kaynak == "sentetik":
        satirlar += ["", "Not: sentetik karede canlı yok; gerçek ölçüm için --video veya --kamera kullanın."]
    ozet = "\n".join(satirlar)
    (kosu / "ozet.txt").write_text(ozet + "\n", encoding="utf-8")
    print("\n" + ozet)
    print(f"\n[BİLGİ] Çıktılar: {kosu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
