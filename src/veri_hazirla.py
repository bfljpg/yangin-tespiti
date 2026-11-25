# -*- coding: utf-8 -*-
"""
Açık veri setlerini (data/ham/ altındaki orijinal arşivler) projenin formatına çevirir.

Kullanım (proje kökünden):
    python src/veri_hazirla.py exdark rtts            # test seti hazırla
    python src/veri_hazirla.py exdark rtts --egitim   # + kalanlardan eğitim seti
    python src/veri_hazirla.py dfire                  # yanlış alarm adayları -> elle kontrol
    python src/veri_hazirla.py dfire-onayla           # kontrol edilenleri test setine al
    python src/veri_hazirla.py forestpersons-indir    # sadece gereken görüntüleri indirir
    python src/veri_hazirla.py forestpersons          # zaten indirilmişse

Girdi (elle veya README'deki komutlarla indirilmiş):
    data/ham/exdark/ExDark.zip, ExDark_Annno.zip, imageclasslist.txt (otomatik indirilir)
    data/ham/rtts/RTTS.zip
    data/ham/dfire/<D-Fire zip'i>
    data/ham/forestpersons/annotations.zip + images/...

Çıktı:
    data/acik/test_seti/<set>_<kosul>_<no>.jpg   data/acik/etiketler/<aynı_ad>.txt
    data/acik/etiketler/classes.txt              (sınıf sırası)
    data/acik/kaynak.csv                         (her dosyanın orijinali, set, lisans)
    data/egitim/images|labels/{train,val}        (--egitim ile; test görüntüleri asla girmez)

Görüntüler EXIF'siz JPEG olarak yeniden kaydedilir; böylece kutular ile pikseller
her araçta aynı yönde kalır. Etiketler sadece config.ETIKET_SINIF_ADLARI sınıflarını içerir;
bir görüntüde bu sınıflardan hiçbiri yoksa etiket dosyası boştur (negatif örnek).
"""
import argparse
import csv
import json
import random
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import config

HAM = config.KOK / "data" / "ham"
ACIK = config.KOK / "data" / "acik"
TEST = ACIK / "test_seti"
ETIKET = ACIK / "etiketler"
KONTROL = ACIK / "dfire_kontrol"
SINIF_ID = {ad: i for i, ad in enumerate(config.ETIKET_SINIF_ADLARI)}
RESIM_UZ = {".jpg", ".jpeg", ".png", ".bmp"}

LISANS = {
    "exdark": "ExDark Research Use Terms (ticari olmayan akademik)",
    "rtts": "RESIDE (akademik; lisans metni yayınlanmamış)",
    "dfire": "CC0 1.0",
    "forestpersons": "CC BY-NC-SA 4.0 (ETRI erişim sözleşmesi)",
}


# ===================================================================== Yardımcılar
def ac(zip_yolu, hedef):
    """Arşivi bir kez açar (hedef klasör varsa atlar). __MACOSX çöplerini almaz."""
    if hedef.exists():
        return hedef
    print(f"[BİLGİ] Açılıyor: {zip_yolu.name}")
    with zipfile.ZipFile(zip_yolu) as z:
        for ad in z.namelist():
            if ad.startswith("__MACOSX") or "/._" in ad:
                continue
            z.extract(ad, hedef)   # zipfile '..' ve mutlak yolları temizler
    return hedef


def resim_bul(kok):
    """Klasör altındaki tüm görüntüleri {küçük_harf_stem: yol} olarak döner."""
    return {p.stem.lower(): p for p in kok.rglob("*") if p.suffix.lower() in RESIM_UZ}


def kaydet(kaynak, hedef_jpg):
    """Görüntüyü EXIF'siz RGB JPEG olarak yazar, (genişlik, yükseklik) döner."""
    from PIL import Image
    with Image.open(kaynak) as im:
        im = im.convert("RGB")
        hedef_jpg.parent.mkdir(parents=True, exist_ok=True)
        im.save(hedef_jpg, "JPEG", quality=95)
        return im.size


def yolo_satirlari(kutular, w, h):
    """[(sinif_adi, x, y, bw, bh) piksel] -> YOLO metin satırları (kırpılmış, normalize)."""
    satirlar = []
    for ad, x, y, bw, bh in kutular:
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        satirlar.append(f"{SINIF_ID[ad]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return satirlar


class Yazici:
    """Test ve eğitim çıktısını yazar, kaynak.csv tutar."""

    def __init__(self):
        for k in (TEST, ETIKET):
            k.mkdir(parents=True, exist_ok=True)
        (ETIKET / "classes.txt").write_text("\n".join(config.ETIKET_SINIF_ADLARI) + "\n",
                                            encoding="utf-8")
        self.kaynak_yolu = ACIK / "kaynak.csv"
        yeni = not self.kaynak_yolu.exists()
        self.f = open(self.kaynak_yolu, "a", newline="", encoding="utf-8")
        self.csv = csv.writer(self.f)
        if yeni:
            self.csv.writerow(["dosya", "bolum", "veri_seti", "kosul", "orijinal", "nesne_sayisi",
                               "lisans"])

    def yaz(self, bolum, set_adi, kosul, no, kaynak, kutular):
        """bolum: 'test', 'train' veya 'val'."""
        ad = f"{set_adi}_{kosul}_{no:05d}"
        if bolum == "test":
            img, lbl = TEST / f"{ad}.jpg", ETIKET / f"{ad}.txt"
        else:
            img = config.EGITIM_KLASORU / "images" / bolum / f"{ad}.jpg"
            lbl = config.EGITIM_KLASORU / "labels" / bolum / f"{ad}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
        w, h = kaydet(kaynak, img)
        satir = yolo_satirlari(kutular, w, h)
        lbl.write_text("\n".join(satir) + ("\n" if satir else ""), encoding="utf-8")
        self.csv.writerow([img.name, bolum, set_adi, kosul, str(kaynak.relative_to(config.KOK)),
                           len(satir), LISANS[set_adi]])

    def kapat(self):
        self.f.close()


def onceki_temizle(set_adi):
    """Aynı setin önceki çıktısını siler (tekrar çalıştırmada çift kayıt olmasın)."""
    for k in (TEST, ETIKET, *(config.EGITIM_KLASORU / a / b
                              for a in ("images", "labels") for b in ("train", "val"))):
        if k.exists():
            for p in k.glob(f"{set_adi}_*"):
                p.unlink()
    kaynak = ACIK / "kaynak.csv"
    if kaynak.exists():
        satirlar = kaynak.read_text(encoding="utf-8").splitlines()
        kalan = [s for s in satirlar if f",{set_adi}," not in s]
        kaynak.write_text("\n".join(kalan) + "\n", encoding="utf-8")


def egitime_bol(liste, en_fazla, rng):
    """Eğitim havuzunu karıştırıp en fazla N tanesini %85 train / %15 val böler."""
    liste = list(liste)
    rng.shuffle(liste)
    liste = liste[:en_fazla]
    n_val = max(1, int(len(liste) * 0.15)) if liste else 0
    return [("val", x) for x in liste[:n_val]] + [("train", x) for x in liste[n_val:]]


# ===================================================================== ExDark
EXDARK_ISIK = {1: "low", 2: "ambient", 3: "object", 4: "single", 5: "weak",
               6: "strong", 7: "screen", 8: "window", 9: "shadow", 10: "twilight"}
EXDARK_SINIF = {"People": "person", "Cat": "cat", "Dog": "dog"}
EXDARK_LISTE_URL = ("https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/"
                    "master/Groundtruth/imageclasslist.txt")


def exdark(yazici, args, rng):
    kok = HAM / "exdark"
    for gerekli in ("ExDark.zip", "ExDark_Annno.zip"):
        if not (kok / gerekli).exists():
            print(f"[ATLANDI] exdark: {kok / gerekli} yok.")
            return
    liste = kok / "imageclasslist.txt"
    if not liste.exists():
        urllib.request.urlretrieve(EXDARK_LISTE_URL, liste)
    resimler = resim_bul(ac(kok / "ExDark.zip", kok / "acik_resim"))
    etiket_kok = ac(kok / "ExDark_Annno.zip", kok / "acik_etiket")
    # 'x.jpg.txt' -> 'x' (uzantı büyük/küçük harf farklarına karşı stem ile eşleştir)
    etiketler = {Path(p.name[:-4]).stem.lower(): p for p in etiket_kok.rglob("*.txt")}

    test_havuz, egitim_havuz = [], []
    for satir in liste.read_text(encoding="utf-8").splitlines()[1:]:
        p = satir.split()
        if len(p) < 5:
            continue
        ad, isik, bolum = p[0], int(p[2]), int(p[4])
        resim, etiket = resimler.get(Path(ad).stem.lower()), etiketler.get(Path(ad).stem.lower())
        if resim is None or etiket is None:
            continue
        kutular = []
        for s in etiket.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            q = s.split()
            if len(q) >= 5 and q[0] in EXDARK_SINIF:
                kutular.append((EXDARK_SINIF[q[0]], *map(float, q[1:5])))
        oge = (EXDARK_ISIK.get(isik, "bilinmiyor"), resim, kutular)
        # Yazarların kendi ayrımı: 3 = test; 1-2 = eğitim/doğrulama
        (test_havuz if bolum == 3 else egitim_havuz).append(oge)

    rng.shuffle(test_havuz)
    secilen = test_havuz[:args.ornek]
    for i, (kosul, resim, kutular) in enumerate(secilen):
        yazici.yaz("test", "exdark", kosul, i, resim, kutular)
    print(f"[TAMAM] exdark: {len(secilen)} test görüntüsü (yazarların test bölümünden)")
    if args.egitim:
        for i, (bolum, (kosul, resim, kutular)) in enumerate(
                egitime_bol(egitim_havuz, args.egitim_max, rng)):
            yazici.yaz(bolum, "exdark", kosul, i, resim, kutular)
        print(f"[TAMAM] exdark: {min(len(egitim_havuz), args.egitim_max)} eğitim görüntüsü")


# ===================================================================== RTTS
def rtts(yazici, args, rng):
    kok = HAM / "rtts"
    if not (kok / "RTTS.zip").exists():
        print(f"[ATLANDI] rtts: {kok / 'RTTS.zip'} yok.")
        return
    acik = ac(kok / "RTTS.zip", kok / "acik")
    resimler = resim_bul(acik)
    ogeler = []
    for xml in sorted(acik.rglob("*.xml")):
        kok_xml = ET.parse(xml).getroot()
        resim = resimler.get(xml.stem.lower())
        if resim is None:
            continue
        kutular = []
        for o in kok_xml.iter("object"):
            if (o.findtext("name") or "").strip().lower() != "person":
                continue
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            kutular.append(("person", x1, y1, x2 - x1, y2 - y1))
        ogeler.append((resim, kutular))
    if not ogeler:
        print("[UYARI] rtts: XML etiket bulunamadı; arşiv yapısını kontrol edin.")
        return
    rng.shuffle(ogeler)   # RTTS'nin resmi ayrımı yok: rastgele (tohumlu) seçim
    test, kalan = ogeler[:args.ornek], ogeler[args.ornek:]
    for i, (resim, kutular) in enumerate(test):
        yazici.yaz("test", "rtts", "pus", i, resim, kutular)
    print(f"[TAMAM] rtts: {len(test)} test görüntüsü (toplam {len(ogeler)} içinden rastgele)")
    if args.egitim:
        for i, (bolum, (resim, kutular)) in enumerate(egitime_bol(kalan, args.egitim_max, rng)):
            yazici.yaz(bolum, "rtts", "pus", i, resim, kutular)
        print(f"[TAMAM] rtts: {min(len(kalan), args.egitim_max)} eğitim görüntüsü")


# ===================================================================== D-Fire
DFIRE_SINIF = {0: "duman", 1: "ates"}   # DOĞRULANMADI: README numara vermiyor; yaygın kullanım 0=smoke, 1=fire


def dfire(yazici, args, rng):
    """D-Fire'da canlı etiketi YOK. Bu yüzden önce elle kontrol klasörüne konur."""
    kok = HAM / "dfire"
    ziplar = sorted(kok.glob("*.zip"))
    if not ziplar:
        print(f"[ATLANDI] dfire: {kok} altında zip yok (OneDrive'dan elle indirin, README).")
        return
    acik = kok / "acik"
    for z in ziplar:
        ac(z, acik / z.stem)
    # Sadece D-Fire'ın test bölümünden al (klasör yolunda 'test' geçenler)
    resimler = [p for p in acik.rglob("*") if p.suffix.lower() in RESIM_UZ
                and "test" in [s.lower() for s in p.parts]]
    if not resimler:
        resimler = [p for p in acik.rglob("*") if p.suffix.lower() in RESIM_UZ]
    rng.shuffle(resimler)
    if KONTROL.exists():
        shutil.rmtree(KONTROL)
    KONTROL.mkdir(parents=True)
    sayac = 0
    for resim in resimler:
        if sayac >= args.ornek:
            break
        lbl = resim.parent.parent / "labels" / f"{resim.stem}.txt"
        siniflar = set()
        if lbl.exists():
            siniflar = {int(float(s.split()[0])) for s in lbl.read_text().splitlines() if s.strip()}
        kosul = "-".join(DFIRE_SINIF[c] for c in sorted(siniflar) if c in DFIRE_SINIF) or "yok"
        hedef = KONTROL / f"dfire_{kosul}_{sayac:05d}.jpg"
        kaydet(resim, hedef)
        with (KONTROL / "kaynak.txt").open("a", encoding="utf-8") as f:
            f.write(f"{hedef.name}\t{resim.relative_to(config.KOK)}\n")
        sayac += 1
    print(f"[TAMAM] dfire: {sayac} görüntü {KONTROL} klasörüne kondu.\n"
          "  Explorer'da büyük simge görünümünde açın; içinde İNSAN veya HAYVAN olanları SİLİN.\n"
          "  Sonra: python src/veri_hazirla.py dfire-onayla")


def dfire_onayla(yazici, args, rng):
    if not KONTROL.exists():
        print("[BİLGİ] Kontrol klasörü yok; önce 'dfire' çalıştırın.")
        return
    kaynaklar = dict(s.split("\t") for s in
                     (KONTROL / "kaynak.txt").read_text(encoding="utf-8").splitlines() if s)
    kalan = sorted(KONTROL.glob("dfire_*.jpg"))
    for p in kalan:
        shutil.copy2(p, TEST / p.name)
        (ETIKET / f"{p.stem}.txt").write_text("", encoding="utf-8")   # canlı yok = boş etiket
        kosul = p.stem.split("_")[1]
        yazici.csv.writerow([p.name, "test", "dfire", kosul, kaynaklar.get(p.name, ""), 0,
                             LISANS["dfire"] + " (elle kontrol edildi: canlı yok)"])
    print(f"[TAMAM] dfire: {len(kalan)} negatif görüntü test setine eklendi "
          f"({len(kaynaklar) - len(kalan)} tanesi elle çıkarılmış).")


# ===================================================================== ForestPersons
def forestpersons(yazici, args, rng):
    kok = HAM / "forestpersons"
    if (kok / "annotations.zip").exists():
        ac(kok / "annotations.zip", kok)
    test_json = next(iter(sorted(kok.rglob("test.json"))), None)
    if test_json is None:
        print(f"[ATLANDI] forestpersons: {kok} altında annotations/test.json yok (README).")
        return
    resim_kok = kok / "images"

    def yukle(js):
        d = json.loads(js.read_text(encoding="utf-8"))
        kutular = {}
        for a in d["annotations"]:
            kutular.setdefault(a["image_id"], []).append(a)
        return [(im, kutular.get(im["id"], [])) for im in d["images"]]

    def kosul_bul(anns):
        # Görüntüdeki en düşük görünürlük oranı (20/40/70/100) koşul olarak kullanılır
        gor = [a.get("visibility") for a in anns if a.get("visibility") is not None]
        return f"gorunurluk{min(int(float(g)) for g in gor)}" if gor else "orman"

    def islenebilir(liste):
        sonuc = []
        for im, anns in liste:
            yol = resim_kok / im["file_name"]
            if not yol.exists():
                yol = resim_kok / Path(im["file_name"]).name
            if yol.exists():
                k = [("person", *map(float, a["bbox"])) for a in anns]
                sonuc.append((kosul_bul(anns), yol, k))
        return sonuc

    test = islenebilir(yukle(test_json))
    if not test:
        print("[UYARI] forestpersons: test.json'daki görüntüler images/ altında bulunamadı.")
        return
    rng.shuffle(test)
    for i, (kosul, yol, k) in enumerate(test[:args.ornek]):
        yazici.yaz("test", "forestpersons", kosul, i, yol, k)
    print(f"[TAMAM] forestpersons: {min(len(test), args.ornek)} test görüntüsü (resmi test bölümü)")
    train_json = test_json.with_name("train.json")
    if args.egitim and train_json.exists():
        havuz = islenebilir(yukle(train_json))
        for i, (bolum, (kosul, yol, k)) in enumerate(egitime_bol(havuz, args.egitim_max, rng)):
            yazici.yaz(bolum, "forestpersons", kosul, i, yol, k)
        print(f"[TAMAM] forestpersons: {min(len(havuz), args.egitim_max)} eğitim görüntüsü")


def forestpersons_indir(yazici, args, rng):
    """
    Tüm seti (96 bin görüntü) indirmek yerine sadece etiketleri ve seçilecek kadar
    görüntüyü indirir. Önce Hugging Face'te ETRI sözleşmesini kabul edip
    'hf auth login' ile giriş yapmış olmanız gerekir (token'ı kendiniz girersiniz).
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[HATA] huggingface_hub yok: pip install huggingface_hub")
        return
    kok = HAM / "forestpersons"
    depo = dict(repo_id="etri/ForestPersons", repo_type="dataset", local_dir=kok)
    try:
        ac(Path(hf_hub_download(filename="annotations.zip", **depo)), kok / "annotations_acik")
    except Exception as e:   # erişim yoksa anlaşılır mesaj
        print(f"[HATA] ForestPersons indirilemedi ({type(e).__name__}). Sözleşmeyi kabul edip\n"
              "  'hf auth login' ile giriş yaptınız mı? https://huggingface.co/datasets/etri/ForestPersons")
        return
    for js, n in (("test.json", args.ornek), ("train.json", args.egitim_max if args.egitim else 0)):
        yol = next(iter(sorted(kok.rglob(js))), None)
        if yol is None or n == 0:
            continue
        resimler = json.loads(yol.read_text(encoding="utf-8"))["images"]
        rng.shuffle(resimler)
        for i, im in enumerate(resimler[:n]):
            if not (kok / "images" / im["file_name"]).exists():
                hf_hub_download(filename=f"images/{im['file_name']}", **depo)
            if i % 100 == 0:
                print(f"[BİLGİ] {js}: {i}/{n} görüntü")
    forestpersons(yazici, args, rng)


# ===================================================================== Ana
ISLEMLER = {"exdark": exdark, "rtts": rtts, "dfire": dfire, "dfire-onayla": dfire_onayla,
            "forestpersons": forestpersons, "forestpersons-indir": forestpersons_indir}


def main():
    ap = argparse.ArgumentParser(description="Açık veri setlerini proje formatına çevirir")
    ap.add_argument("setler", nargs="+", choices=list(ISLEMLER))
    ap.add_argument("--ornek", type=int, default=500, help="set başına test görüntüsü sayısı")
    ap.add_argument("--egitim", action="store_true", help="kalan görüntülerden eğitim seti de yaz")
    ap.add_argument("--egitim-max", type=int, default=2000, help="set başına eğitim görüntüsü üst sınırı")
    ap.add_argument("--tohum", type=int, default=0, help="rastgele seçim tohumu (tekrarlanabilirlik)")
    args = ap.parse_args()

    # Aynı setin önceki çıktısını sil (dfire kontrol klasörü korunur, sadece test kayıtları gider)
    for s in args.setler:
        onceki_temizle(s.split("-")[0])
    yazici = Yazici()
    try:
        for s in args.setler:
            # Her set kendi tohumlu üretecini alır: seçim, diğer setlerin varlığından bağımsız
            ISLEMLER[s](yazici, args, random.Random(f"{args.tohum}-{s}"))
    finally:
        yazici.kapat()
    if args.egitim:
        print("[UYARI] Eğitim setinde horse/cow/sheep/bird örneği yok; bu verilerle ince ayar\n"
              "  bu sınıfları unutturabilir. Eğitim öncesi COCO'dan bu sınıflar eklenmeli.")
    print(f"\nTest için: python src/eval.py --test-seti {TEST.relative_to(config.KOK)} "
          f"--etiketler {ETIKET.relative_to(config.KOK)} --ad acik")
    return 0


if __name__ == "__main__":
    sys.exit(main())
