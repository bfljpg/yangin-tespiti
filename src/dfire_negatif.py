# -*- coding: utf-8 -*-
"""
v4 eğitimi için D-Fire'dan "zor negatif" adayları hazırlar (içinde canlı olmayan,
ama ateş/duman olan sahneler). Tek komut:

    python src/dfire_negatif.py                 # 500 aday, tohum 0
    python src/dfire_negatif.py --adet 600 --tohum 1

Ne yapar:
  1. Test setindeki 461 D-Fire görüntüsünün orijinal dosya adlarını
     data/acik/dfire_test_dislanan.txt dosyasına yazar (eğitime ASLA girmemeli).
  2. Aday havuzunu YALNIZCA D-Fire'ın train/ bölümünden alır (test setine alınanlar
     test/ bölümündendi). Üstüne, test görüntülerine çok benzeyenleri (dHash, video karesi
     gibi) atar.
  3. Aday dağılımı test setindeki dağılıma yakın tutulur (yok / duman / ateş / ikisi).
  4. Adayları data/acik/dfire_v4_kontrol/ klasörüne koyar. ELLE KONTROL gerekir:
     içinde insan veya hayvan olan görüntüler silinecek.
  5. Hazır model ve v3 bir şey bulduysa görüntü model_isaretli/ alt klasörüne konur.
     Bu OTOMATİK ELEME DEĞİL: işaretli görüntü ya gerçek bir canlı içerir (silinmeli) ya da
     modelin yanlış alarmıdır (tam istediğimiz zor negatif, kalmalı). Karar sizin.
"""
import argparse
import csv
import random
import shutil
import sys

import config

ACIK = config.KOK / "data" / "acik"
DFIRE = config.KOK / "data" / "ham" / "dfire" / "acik"
KONTROL = ACIK / "dfire_v4_kontrol"
RESIM_UZ = {".jpg", ".jpeg", ".png"}
SINIF = {0: "duman", 1: "ates"}   # D-Fire etiketleri (örnek görüntülerle doğrulandı)
KOSULLAR = ["yok", "duman", "ates", "duman-ates"]


def dhash(kare, cv2):
    """64 bit fark özeti: çok benzer görüntüleri (video karesi gibi) yakalamak için."""
    k = cv2.resize(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (k[:, 1:] > k[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def oku(yol, cv2, np):
    # Türkçe karakterli yollar için imread yerine imdecode
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def kosul_bul(lbl):
    """Etiket dosyasından koşul adı: yok / duman / ates / duman-ates."""
    if not lbl.exists():
        return "yok"
    s = {int(float(l.split()[0])) for l in lbl.read_text().splitlines() if l.strip()}
    return "-".join(SINIF[c] for c in sorted(s) if c in SINIF) or "yok"


def main():
    ap = argparse.ArgumentParser(description="v4 için D-Fire zor negatif adayları")
    ap.add_argument("--adet", type=int, default=500, help="kontrole sunulacak aday sayısı")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--benzerlik", type=int, default=6,
                    help="test görüntüsüne dHash farkı bu değerin altındaysa aday atılır")
    args = ap.parse_args()

    import cv2
    import numpy as np

    kaynak_csv = ACIK / "kaynak.csv"
    if not kaynak_csv.exists() or not DFIRE.exists():
        print("[HATA] data/acik/kaynak.csv veya data/ham/dfire/acik yok.")
        return 1

    # --- 1) Test setindeki D-Fire orijinalleri (eğitim dışı) ve koşul dağılımı
    test_orj = []
    test_dagilim = {k: 0 for k in KOSULLAR}
    with kaynak_csv.open(encoding="utf-8") as f:
        for s in csv.DictReader(f):
            if s["veri_seti"] == "dfire":
                test_orj.append(s["orijinal"].replace("\\", "/"))
                if s["kosul"] in test_dagilim:
                    test_dagilim[s["kosul"]] += 1
    test_adlari = {o.rsplit("/", 1)[-1] for o in test_orj}
    (ACIK / "dfire_test_dislanan.txt").write_text("\n".join(sorted(test_adlari)) + "\n",
                                                  encoding="utf-8")
    print(f"[BİLGİ] Test setindeki D-Fire görüntüsü: {len(test_adlari)} "
          f"-> data/acik/dfire_test_dislanan.txt")

    # --- 2) Aday havuzu: yalnızca train/ bölümü, test adlarını dışla
    havuz = [p for p in DFIRE.rglob("*") if p.suffix.lower() in RESIM_UZ
             and "train" in [x.lower() for x in p.parts] and p.name not in test_adlari]
    if not havuz:
        print("[HATA] D-Fire train/ görüntüsü bulunamadı (zip açılmamış olabilir).")
        return 1
    print(f"[BİLGİ] Train havuzu: {len(havuz)} görüntü")

    test_hash = []
    for o in test_orj:
        p = config.KOK / o
        if p.exists():
            k = oku(p, cv2, np)
            if k is not None:
                test_hash.append(dhash(k, cv2))
    print(f"[BİLGİ] Benzerlik kontrolü için {len(test_hash)} test görüntüsü okundu")

    # --- 3) Test dağılımına yakın, tohumlu örnekleme
    toplam = sum(test_dagilim.values())
    rng = random.Random(f"{args.tohum}-dfire-v4")
    gruplar = {k: [] for k in KOSULLAR}
    for p in havuz:
        k = kosul_bul(p.parent.parent / "labels" / f"{p.stem}.txt")
        if k in gruplar:
            gruplar[k].append(p)
    for g in gruplar.values():
        rng.shuffle(g)

    secilen, atilan_benzer = [], 0
    for kosul in KOSULLAR:
        hedef = round(args.adet * test_dagilim[kosul] / toplam)
        al = 0
        for p in gruplar[kosul]:
            if al >= hedef:
                break
            k = oku(p, cv2, np)
            if k is None:
                continue
            h = dhash(k, cv2)
            if any(bin(h ^ t).count("1") < args.benzerlik for t in test_hash):
                atilan_benzer += 1
                continue
            secilen.append((kosul, p, k))
            al += 1
        print(f"[BİLGİ] {kosul:11s}: hedef {hedef:4d}, alınan {al:4d} (havuz {len(gruplar[kosul])})")
    print(f"[BİLGİ] Test görüntüsüne çok benzediği için atılan aday: {atilan_benzer}")

    # --- 4) Model ipucu (otomatik eleme DEĞİL): hazır model + v3
    import dedektor as dm
    isaret = {}
    for ad, dosya, imgsz in (("hazir", "yolov10n.pt", 640), ("v3", "yolov10s_canli_960.pt", 960)):
        if not (config.MODEL_KLASORU / dosya).exists():
            print(f"[UYARI] {dosya} yok, {ad} ipucu atlandı.")
            continue
        config.GORUNTU_BOYUTU = imgsz
        d = dm.Dedektor(cihaz="cpu", min_guven=0.25, model_dosyasi=dosya)
        for kosul, p, k in secilen:
            t, _ = d.infer(k)
            if t:
                isaret.setdefault(p.name, []).append(
                    f"{ad}:{t[0]['sinif']}:{max(x['guven'] for x in t):.2f}")

    # --- 5) Çıktı klasörü
    if KONTROL.exists():
        shutil.rmtree(KONTROL)
    (KONTROL / "model_isaretli").mkdir(parents=True)
    satirlar = []
    for sira, (kosul, p, k) in enumerate(secilen):
        ad = f"dfire4_{kosul}_{sira:04d}.jpg"
        ip = "; ".join(isaret.get(p.name, []))
        hedef_yol = KONTROL / ("model_isaretli" if ip else ".") / ad
        ok, buf = cv2.imencode(".jpg", k, [cv2.IMWRITE_JPEG_QUALITY, 95])
        hedef_yol.write_bytes(buf.tobytes())
        satirlar.append({"dosya": ad, "kosul": kosul, "orijinal": str(p.relative_to(config.KOK)),
                         "model_ipucu": ip})
    with (KONTROL / "kaynak.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "kosul", "orijinal", "model_ipucu"])
        w.writeheader()
        w.writerows(satirlar)
    isaretli = sum(1 for s in satirlar if s["model_ipucu"])
    print(f"\n[TAMAM] {len(satirlar)} aday -> {KONTROL}\n"
          f"  {isaretli} görüntü model_isaretli/ altında (modelin bir şey bulduğu görüntüler).\n"
          f"  Explorer'da büyük simge görünümünde açıp içinde İNSAN veya HAYVAN olanları SİLİN.\n"
          f"  model_isaretli/ altındakilere dikkat edin: gerçek canlı varsa silin,\n"
          f"  yoksa (yanlış alarm) bırakın; asıl işe yarayanlar bunlar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
