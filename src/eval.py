# -*- coding: utf-8 -*-
"""
Etiketli test setinden başarı oranı hesaplama.

Kullanım (proje kökünden):
    python src/eval.py
    python src/eval.py --cihaz cpu
    python src/eval.py --hedef ates --test-seti data/ates/test_seti --etiketler data/ates/etiketler
        # ateş modeli (test seti: python src/ates_veri.py); sütun "gercek_ates" olur

Girdi:
    data/test_seti/<kosul>_<no>.jpg     örn. 2m_gunisigi_001.jpg
    data/etiketler/<aynı_ad>.txt        YOLO formatı: sinif cx cy w h (0-1 arası)
    - Etiket dosyası VAR ama BOŞ  -> görüntüde canlı yok (negatif örnek, yanlış alarm ölçer)
    - Etiket dosyası YOK          -> görüntü değerlendirmeye alınmaz (etiketsiz)
    - Sınıf numaraları: data/etiketler/classes.txt varsa oradaki sıra,
      yoksa config.ETIKET_SINIF_ADLARI.

Koşul, dosya adındaki son '_' öncesi kısımdır: 2m_gunisigi_001 -> "2m_gunisigi".

Çıktı: runs/eval_<zaman>/
    goruntu_sonuclari.csv : görüntü başına TP/FP/FN ve çıkarım süresi
    ozet.csv              : koşula göre doğru tespit oranı, yanlış alarm, ort. çıkarım
    ozet.txt              : aynı özet tablo (rapora kopyalamak için)
    ayarlar.json
"""
import argparse
import csv
import json
import statistics
import sys
from datetime import datetime

import config


def kosul_ayir(stem):
    """'2m_gunisigi_001' -> '2m_gunisigi'. Önek yoksa 'kosulsuz'."""
    parcalar = stem.split("_")
    return "_".join(parcalar[:-1]) if len(parcalar) > 1 else "kosulsuz"


def etiket_sinif_adlari():
    classes = config.ETIKET_KLASORU / "classes.txt"
    if classes.exists():
        adlar = [s.strip() for s in classes.read_text(encoding="utf-8").splitlines() if s.strip()]
        print(f"[BİLGİ] Sınıf adları classes.txt'den: {adlar}")
        return adlar
    return list(config.ETIKET_SINIF_ADLARI)


def etiket_oku(yol, w, h, adlar):
    """YOLO etiketini piksel xyxy kutulara çevirir."""
    kutular = []
    for satir in yol.read_text(encoding="utf-8").splitlines():
        p = satir.split()
        if len(p) < 5:
            continue
        sid = int(float(p[0]))
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        ad = adlar[sid] if 0 <= sid < len(adlar) else f"sinif{sid}"
        kutular.append({"sinif": ad,
                        "kutu": ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                 (cx + bw / 2) * w, (cy + bh / 2) * h)})
    return kutular


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def eslestir(tahminler, gercekler):
    """Güvene göre sıralı açgözlü eşleştirme. (TP, FP, FN) döner."""
    kullanildi = [False] * len(gercekler)
    tp = fp = 0
    for t in sorted(tahminler, key=lambda d: -d["guven"]):
        en_iyi, en_iyi_i = 0.0, -1
        for i, g in enumerate(gercekler):
            if kullanildi[i]:
                continue
            if config.SINIF_SIKI_ESLESME and g["sinif"] != t["sinif"]:
                continue
            o = iou(t["kutu"], g["kutu"])
            if o > en_iyi:
                en_iyi, en_iyi_i = o, i
        if en_iyi_i >= 0 and en_iyi >= config.IOU_ESIGI:
            kullanildi[en_iyi_i] = True
            tp += 1
        else:
            fp += 1
    return tp, fp, kullanildi.count(False)


def oran(pay, payda):
    return f"{pay / payda:.3f}" if payda else "-"


def main():
    ap = argparse.ArgumentParser(description="Test setinden başarı oranı")
    ap.add_argument("--cihaz", choices=["auto", "cuda", "cpu", "dml"], default=None)
    ap.add_argument("--gpu-id", type=int, help="birden çok GPU varsa hangisi (varsayılan config.GPU_ID)")
    ap.add_argument("--test-seti", help="görüntü klasörü (varsayılan config.TEST_SETI_KLASORU)")
    ap.add_argument("--etiketler", help="etiket klasörü (varsayılan config.ETIKET_KLASORU)")
    ap.add_argument("--ad", default="", help="çıktı klasör adına eklenecek kısa isim (örn. acik)")
    ap.add_argument("--model", help="models/ altındaki ağırlık (varsayılan config.MODEL_DOSYASI)")
    ap.add_argument("--esikler", help="virgülle ayrılmış güven eşikleri, örn. 0.10,0.25,0.50 "
                                      "(varsayılan config.GUVEN_ESIGI). Çıkarım bir kez yapılır.")
    ap.add_argument("--imgsz", type=int, help="model giriş boyutu (varsayılan config.GORUNTU_BOYUTU)")
    ap.add_argument("--canli", action="store_true",
                    help="tüm hedef sınıfları tek 'canli' sınıfı say (tek sınıflı modeller ve "
                         "7 sınıflı modelle adil karşılaştırma için)")
    ap.add_argument("--hedef", choices=["ates"],
                    help="ateş modelini ölç: model ve giriş boyutu config.ATES_* değerlerinden "
                         "gelir (--model/--imgsz ezer), yalnız ates kutuları sayılır")
    args = ap.parse_args()
    if args.hedef and args.canli:
        ap.error("--hedef ile --canli birlikte kullanılamaz")
    if args.hedef:
        args.model = args.model or config.ATES_MODEL_DOSYASI
        args.imgsz = args.imgsz or config.ATES_GORUNTU_BOYUTU
    esikler = ([float(x) for x in args.esikler.split(",")] if args.esikler
               else [config.GUVEN_ESIGI])
    if args.imgsz:
        config.GORUNTU_BOYUTU = args.imgsz
    if args.gpu_id is not None:
        config.GPU_ID = args.gpu_id
    if args.canli:
        config.SINIF_SIKI_ESLESME = False

    # Klasörler komut satırından verildiyse config'i bu koşu için ez (ayarlar.json'a da yansır)
    from pathlib import Path
    if args.test_seti:
        config.TEST_SETI_KLASORU = Path(args.test_seti).resolve()
    if args.etiketler:
        config.ETIKET_KLASORU = Path(args.etiketler).resolve()

    # --- Girdileri kontrol et (model yüklemeden önce; boşsa hata vermeden çık)
    if not config.TEST_SETI_KLASORU.exists():
        print(f"[BİLGİ] Test seti klasörü yok: {config.TEST_SETI_KLASORU}")
        return 0
    goruntuler = sorted(p for p in config.TEST_SETI_KLASORU.iterdir()
                        if p.suffix.lower() in config.GORUNTU_UZANTILARI)
    if not goruntuler:
        print(f"[BİLGİ] Test görüntüsü yok: {config.TEST_SETI_KLASORU}")
        return 0
    etiketli = [p for p in goruntuler if (config.ETIKET_KLASORU / f"{p.stem}.txt").exists()]
    etiketsiz = len(goruntuler) - len(etiketli)
    if not etiketli:
        print(f"[BİLGİ] Etiket yok: {len(goruntuler)} görüntü var ama "
              f"{config.ETIKET_KLASORU} altında eşleşen .txt etiketi yok. Değerlendirme yapılmadı.")
        return 0
    if etiketsiz:
        print(f"[UYARI] {etiketsiz} görüntünün etiketi yok, değerlendirmeye alınmadı.")

    import cv2
    import numpy as np
    from dedektor import Dedektor
    try:
        dedektor = Dedektor(cihaz=args.cihaz, model_dosyasi=args.model,
                            min_guven=min(esikler), imgsz=config.GORUNTU_BOYUTU,
                            hedefler=[args.hedef] if args.hedef else None)
    except (FileNotFoundError, ValueError) as e:
        print(f"[HATA] {e}")
        return 1
    dedektor.isinma()
    adlar = etiket_sinif_adlari()
    hedefler = {args.hedef} if args.hedef else set(config.HEDEF_SINIFLAR)
    gercek_sutunu = f"gercek_{args.hedef or 'canli'}"

    zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
    kosu = config.RUNS_KLASORU / (f"eval_{zaman}_{args.ad}" if args.ad else f"eval_{zaman}")
    kosu.mkdir(parents=True, exist_ok=True)

    satirlar = []
    for yol in etiketli:
        # cv2.imread Windows'ta Türkçe karakterli yollarda başarısız olur; bu yol güvenli
        kare = cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)
        if kare is None:
            print(f"[UYARI] Okunamadı, atlandı: {yol.name}")
            continue
        h, w = kare.shape[:2]
        gercek = [g for g in etiket_oku(config.ETIKET_KLASORU / f"{yol.stem}.txt", w, h, adlar)
                  if g["sinif"] in hedefler]
        tespitler, cikarim_ms = dedektor.infer(kare)   # en düşük eşikte bir kez
        if args.canli:  # sınıf ayrımını kaldır
            gercek = [dict(g, sinif="canli") for g in gercek]
            tespitler = [dict(d, sinif="canli") for d in tespitler]
        for esik in esikler:
            tahmin = [d for d in tespitler if d["guven"] >= esik]
            tp, fp, fn = eslestir(tahmin, gercek)
            satirlar.append({"esik": esik, "dosya": yol.name, "kaynak": yol.stem.split("_")[0],
                             "kosul": kosul_ayir(yol.stem),
                             "gercek": len(gercek), "tahmin": len(tahmin),
                             "tp": tp, "fp": fp, "fn": fn, "cikarim_ms": round(cikarim_ms, 2)})

    if not satirlar:
        print("[BİLGİ] Okunabilen etiketli görüntü yok.")
        return 0

    with open(kosu / "goruntu_sonuclari.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yaz.writeheader()
        yaz.writerows(satirlar)

    # --- Her eşik için: kaynağa göre, koşula göre ve TOPLAM özet
    ozet = []
    for esik in esikler:
        sat = [s for s in satirlar if s["esik"] == esik]
        gruplar = ([("KAYNAK:" + k, [s for s in sat if s["kaynak"] == k])
                    for k in sorted({s["kaynak"] for s in sat})]
                   + [(k, [s for s in sat if s["kosul"] == k])
                      for k in sorted({s["kosul"] for s in sat})]
                   + [("TOPLAM", sat)])
        for ad, grup in gruplar:
            g = sum(s["gercek"] for s in grup)
            tp = sum(s["tp"] for s in grup)
            fp = sum(s["fp"] for s in grup)
            negatif = [s for s in grup if s["gercek"] == 0]
            alarmli = sum(1 for s in negatif if s["fp"] > 0)
            ms = [s["cikarim_ms"] for s in grup]
            ozet.append({
                "esik": esik,
                "kosul": ad,
                "goruntu": len(grup),
                gercek_sutunu: g,
                "dogru_tespit": tp,
                "dogru_tespit_orani": oran(tp, g),      # TP / gerçek canlı (recall)
                "kesinlik": oran(tp, tp + fp),          # TP / tüm tahminler
                "yanlis_alarm": fp,                     # eşleşmeyen tahmin sayısı
                "bos_goruntu": len(negatif),
                "alarmli_bos_goruntu": alarmli,
                "alarm_orani_bos": oran(alarmli, len(negatif)),  # D-Fire yanlış alarm oranı
                "ort_cikarim_ms": f"{statistics.mean(ms):.2f}",
                "medyan_cikarim_ms": f"{statistics.median(ms):.2f}",
            })

    with open(kosu / "ozet.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=list(ozet[0].keys()))
        yaz.writeheader()
        yaz.writerows(ozet)

    # Düz metin tablo (eşik başına bir blok)
    bilgi = ((f"hedef: {args.hedef} | " if args.hedef else "") +
             f"Cihaz: {dedektor.cihaz_aciklama} ({dedektor.arka_uc}) | "
             f"giriş boyutu {config.GORUNTU_BOYUTU} | eşikler {esikler} | "
             f"IoU eşiği {config.IOU_ESIGI} | canlı modu {args.canli} | "
             f"sınıf sıkı eşleşme {config.SINIF_SIKI_ESLESME} | "
             f"etiketli {len(set(s['dosya'] for s in satirlar))} / toplam {len(goruntuler)} görüntü")
    metin = bilgi + "\n"
    basliklar = [b for b in ozet[0].keys() if b != "esik"]
    for esik in esikler:
        blok = [{b: o[b] for b in basliklar} for o in ozet if o["esik"] == esik]
        genislik = {b: max(len(b), *(len(str(o[b])) for o in blok)) for b in basliklar}
        tablo = [" | ".join(b.ljust(genislik[b]) for b in basliklar),
                 "-+-".join("-" * genislik[b] for b in basliklar)]
        tablo += [" | ".join(str(o[b]).ljust(genislik[b]) for b in basliklar) for o in blok]
        metin += f"\n== Güven eşiği {esik} ==\n" + "\n".join(tablo) + "\n"
    (kosu / "ozet.txt").write_text(metin, encoding="utf-8")

    ayarlar = {k: (str(v) if hasattr(v, "anchor") else v)
               for k, v in vars(config).items() if k.isupper()}
    ayarlar.update(model=dedektor.bilgi(), baslangic=zaman, python=sys.version.split()[0],
                   etiket_sinif_adlari=adlar, esikler=esikler, canli_modu=args.canli,
                   imgsz=config.GORUNTU_BOYUTU, hedef=args.hedef)
    (kosu / "ayarlar.json").write_text(json.dumps(ayarlar, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    print("\n" + metin)
    print(f"[BİLGİ] Çıktılar: {kosu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
