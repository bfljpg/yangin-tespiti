# -*- coding: utf-8 -*-
"""
Canlı tespit + karar mantığı + loglama.

Kullanım (proje kökünden):
    python src/detect.py                         # config'teki kamera
    python src/detect.py --kamera 1              # başka kamera indeksi
    python src/detect.py --kamera-listele        # hangi indekste kamera var?
    python src/detect.py --kamera-test --kamera 1  # kamerayı modelsiz, tüm modlarda ölç (FPS darboğazı için)
    python src/detect.py --cihaz-bilgi           # hangi GPU/arka uç kullanılacak? (kamera/model gerekmez)
    python src/detect.py --test-mode --video yol/video.mp4   # video dosyasından
    python src/detect.py --test-mode             # sentetik kareler (kamera gerekmez)

Tuşlar: 'a' = ATIŞ onayı (sadece HAZIR iken), 'q' / ESC = çıkış.

models/ altında ateş modeli (config.ATES_MODEL_DOSYASI) varsa alev kırmızı 'ates' kutusuyla
etiketlenir; ateş HAZIR/ATIŞ kararına girmez. Kapatmak için --ates-yok.

Her koşuda runs/<zaman_damgasi>/ altına yazılır:
    log.csv     : her karede her tespit (hedef ve ateş) için bir satır; tespit yoksa sınıf boş.
                  cikarim_ms canlı modelinin, ates_cikarim_ms ateş modelinin süresidir
    events.csv  : HEDEF_GORULDU, HAZIR, ATIS, ATIS_REDDEDILDI, HAZIR_IPTAL, HEDEF_KAYBOLDU
    ayarlar.json: koşunun tüm ayarları ve cihaz bilgisi
    ozet.txt    : koşu sonu ortalama süreler (sadece ölçülen değerler)
    kayit.mp4   : config.VIDEO_KAYDET=True ise
"""
import argparse
import csv
import json
import statistics
import sys
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

import config
from dedektor import Dedektor

BEKLE, HAZIR, ATIS = "BEKLE", "HAZIR", "ATIS"
DURUM_RENK = {BEKLE: (200, 200, 200), HAZIR: (0, 200, 255), ATIS: (0, 0, 255)}


# ===================================================================== Donanım
def atis_komutu_gonder():
    """
    YER TUTUCU: gerçek yangın topu bırakma donanımına komut burada gönderilecek
    (örn. seri port / röle). Şu an sadece log ve ekran mesajı üretilir.
    """
    print("[ATIŞ] Komut gönderildi (yer tutucu, donanım bağlı değil).")


# ===================================================================== Kaynaklar
def kamera_ac(indeks):
    """Kamerayı DirectShow ile açar; açılmazsa anlaşılır hata verir."""
    cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera açılamadı (indeks {indeks}).\n"
            "  - Kamera takılı mı? Başka bir program (Teams, Zoom, Kamera uygulaması) kullanıyor mu?\n"
            "  - Doğru indeksi bulmak için: python src/detect.py --kamera-listele\n"
            "  - Kamerasız deneme için:     python src/detect.py --test-mode")
    if config.KAMERA_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.KAMERA_GENISLIK)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.KAMERA_YUKSEKLIK)
    cap.set(cv2.CAP_PROP_FPS, config.KAMERA_FPS)
    ok, kare = cap.read()
    if not ok or kare is None:
        cap.release()
        raise RuntimeError(f"Kamera {indeks} açıldı ama görüntü okunamadı. "
                           "Kamerayı çıkarıp takın veya başka indeks deneyin.")
    h, w = kare.shape[:2]
    print(f"[BİLGİ] Kamera {indeks}: gerçek çözünürlük {w}x{h} "
          f"(istenen {config.KAMERA_GENISLIK}x{config.KAMERA_YUKSEKLIK}), "
          f"sürücünün bildirdiği FPS {cap.get(cv2.CAP_PROP_FPS):.0f}")
    return cap


def kameralari_listele(en_fazla=6):
    """0..en_fazla-1 indekslerini dener, görüntü verenleri yazar."""
    print("Kameralar taranıyor (DirectShow)...")
    bulunan = 0
    for i in range(en_fazla):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, kare = cap.read()
            if ok and kare is not None:
                h, w = kare.shape[:2]
                print(f"  indeks {i}: AÇIK, varsayılan kare {w}x{h}")
                bulunan += 1
        cap.release()
    if bulunan == 0:
        print("  Hiç kamera bulunamadı.")
    print("C922 hangisiyse config.KAMERA_INDEKSI değerini ona ayarlayın "
          "veya --kamera <indeks> verin.")


def kamera_test(indeks, kare_sayisi=40):
    """
    Kamerayı modelsiz ölçer: biçim (MJPG/varsayılan) x çözünürlük.
    Canlı FPS düşükse sorunun kamerada mı (mod, ışık) yoksa modelde mi olduğunu ayırır.
    Sonuç runs/kamera_test_<zaman>.csv dosyasına da yazılır.
    """
    arka_uclar = [("DSHOW", cv2.CAP_DSHOW)]   # bu OpenCV sürümünde MSMF indeksle açılamıyor
    bicimler = [("MJPG", True), ("varsayilan", False)]
    cozunurlukler = [(1280, 720), (640, 480)]
    print(f"Kamera {indeks} modelsiz ölçülüyor (her satır ~{kare_sayisi} kare). "
          "Ortam ışığı sonucu etkiler; odayı aydınlık tutun.")
    print(f"{'arka_uc':8s} {'biçim':11s} {'istenen':10s} {'gerçek':10s} {'sürücü_fps':>10s} {'ölçülen_fps':>11s}")
    satirlar = []
    for ad, kod in arka_uclar:
        for bicim, mjpg in bicimler:
            for w, h in cozunurlukler:
                cap = cv2.VideoCapture(indeks, kod)
                if not cap.isOpened():
                    print(f"{ad:8s} {bicim:11s} {w}x{h:<6d} AÇILAMADI")
                    satirlar.append([ad, bicim, f"{w}x{h}", "", "", ""])
                    continue
                if mjpg:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, 30)
                for _ in range(5):          # ısınma: ilk kareler yavaş gelir
                    cap.read()
                t0 = time.perf_counter()
                okunan = 0
                for _ in range(kare_sayisi):
                    ok, kare = cap.read()
                    if ok and kare is not None:
                        okunan += 1
                sure = time.perf_counter() - t0
                gw, gh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                surucu = cap.get(cv2.CAP_PROP_FPS)
                fps = okunan / sure if sure > 0 else 0.0
                cap.release()
                print(f"{ad:8s} {bicim:11s} {w}x{h:<6d} {gw}x{gh:<6d} {surucu:10.0f} {fps:11.1f}")
                satirlar.append([ad, bicim, f"{w}x{h}", f"{gw}x{gh}", f"{surucu:.0f}", f"{fps:.1f}"])
    config.RUNS_KLASORU.mkdir(parents=True, exist_ok=True)
    yol = config.RUNS_KLASORU / f"kamera_test_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w_ = csv.writer(f)
        w_.writerow(["arka_uc", "bicim", "istenen", "gercek", "surucu_fps", "olculen_fps"])
        w_.writerows(satirlar)
    print()
    print(f"[BİLGİ] Kaydedildi: {yol}")
    print("Hepsi ~10 FPS ise: ışık düşük olabilir (otomatik pozlama FPS'i düşürür) veya "
          "Logitech ayarlarında 'düşük ışık düzeltmesi/RightLight' açıktır.")
    print("Biri ~30 FPS ise: o satırın arka uç/biçim/çözünürlüğünü config.py'ye yazın.")


class SentetikKaynak:
    """Kamera/video olmadan boru hattını denemek için yapay kareler üretir.
    Bu karelerde canlı olmadığı için tespit beklenmez; sadece hattın çalıştığını
    ve süre ölçümlerini doğrulamak içindir."""

    def __init__(self, kare_sayisi=300):
        self.i, self.n = 0, kare_sayisi
        self.rng = np.random.default_rng(0)

    def read(self):
        if self.i >= self.n:
            return False, None
        w, h = config.KAMERA_GENISLIK, config.KAMERA_YUKSEKLIK
        kare = self.rng.integers(0, 60, (h, w, 3), dtype=np.uint8)
        x = int((self.i * 8) % (w - 100))
        cv2.circle(kare, (x + 50, h // 2), 50, (0, 140, 255), -1)
        cv2.putText(kare, "SENTETIK", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 255, 255), 2)
        self.i += 1
        return True, kare

    def release(self):
        pass


# ===================================================================== Ateş modeli
def ates_dedektoru_ac(cihaz):
    """Ateş modelini açar. Dosya yoksa veya yüklenemezse uyarıp None döner:
    ateş yalnız etiket olduğu için canlı tespiti onsuz da çalışmalıdır."""
    yol = config.MODEL_KLASORU / config.ATES_MODEL_DOSYASI
    if not yol.exists():
        print(f"[UYARI] Ateş modeli yok ({yol}); yalnız canlı tespiti yapılacak.")
        return None
    try:
        ates = Dedektor(cihaz=cihaz, model_dosyasi=config.ATES_MODEL_DOSYASI,
                        imgsz=config.ATES_GORUNTU_BOYUTU, hedefler=["ates"])
        ates.isinma()
    except Exception as e:   # bozuk/yanlış dosya demoyu durdurmasın
        print(f"[UYARI] Ateş modeli açılamadı ({type(e).__name__}: {e}); yalnız canlı tespiti yapılacak.")
        return None
    return ates


# ===================================================================== Karar
class KararMantigi:
    """
    BEKLE -> (hedef GUVEN_ESIGI'ni ARDISIK_KARE ardışık karede aşarsa) -> HAZIR
    HAZIR -> (operatör ATIŞ tuşu) -> ATIS -> (gösterim süresi sonra) -> BEKLE
    HAZIR iken hedef kaybolursa -> BEKLE (HAZIR_IPTAL olayı)
    Karar gecikmesi = ATIS zamanı - mevcut ardışık serinin ilk görülme zamanı.
    """

    def __init__(self, olay_yaz):
        self.durum = BEKLE
        self.ardisik = 0
        self.seri_bas = None          # (kare_no, zaman_s) serinin ilk karesi
        self.hazir_zaman = None
        self.atis_bitis = 0.0
        self.olay_yaz = olay_yaz

    def guncelle(self, kare_no, t, tespitler):
        # ATIŞ mesajı gösterilirken karar güncellenmez
        if self.durum == ATIS:
            if t < self.atis_bitis:
                return self.durum
            self.durum, self.ardisik, self.seri_bas = BEKLE, 0, None

        gecen = [d for d in tespitler if d["guven"] >= config.GUVEN_ESIGI]
        if gecen:
            en_iyi = max(gecen, key=lambda d: d["guven"])
            if self.ardisik == 0:
                self.seri_bas = (kare_no, t)
                self.olay_yaz("HEDEF_GORULDU", kare_no, t, en_iyi, self.seri_bas[1])
            self.ardisik += 1
            if self.durum == BEKLE and self.ardisik >= config.ARDISIK_KARE:
                self.durum = HAZIR
                self.hazir_zaman = t
                self.olay_yaz("HAZIR", kare_no, t, en_iyi, self.seri_bas[1])
        else:
            if self.ardisik > 0:
                olay = "HAZIR_IPTAL" if self.durum == HAZIR else "HEDEF_KAYBOLDU"
                self.olay_yaz(olay, kare_no, t, None, self.seri_bas[1])
            self.durum, self.ardisik, self.seri_bas = BEKLE, 0, None
        return self.durum

    def atis_iste(self, kare_no, t):
        if self.durum != HAZIR:
            self.olay_yaz("ATIS_REDDEDILDI", kare_no, t, None,
                          self.seri_bas[1] if self.seri_bas else None)
            print(f"[BİLGİ] ATIŞ reddedildi: durum {self.durum} (HAZIR değil).")
            return False
        self.olay_yaz("ATIS", kare_no, t, None, self.seri_bas[1])
        atis_komutu_gonder()
        self.durum = ATIS
        self.atis_bitis = t + config.ATIS_GOSTERIM_S
        return True


# ===================================================================== Çizim
def ciz(kare, tespitler, fps, durum, ardisik, ates=()):
    for d in ates:
        if d["guven"] < config.ATES_GUVEN_ESIGI:
            continue
        x1, y1, x2, y2 = map(int, d["kutu"])
        cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 0, 255), 2)
        # OpenCV yazı tipi 's' çengelini çizemez; bu yüzden "ates"
        cv2.putText(kare, f"ates {d['guven']:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for d in tespitler:
        x1, y1, x2, y2 = map(int, d["kutu"])
        renk = (0, 255, 0) if d["guven"] >= config.GUVEN_ESIGI else (0, 160, 255)
        cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
        cv2.putText(kare, f"{d['sinif']} {d['guven']:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
    cv2.rectangle(kare, (0, 0), (430, 75), (0, 0, 0), -1)
    cv2.putText(kare, f"FPS: {fps:5.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    cv2.putText(kare, f"DURUM: {durum}  ({ardisik}/{config.ARDISIK_KARE})", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, DURUM_RENK[durum], 2)
    if durum == HAZIR:
        cv2.putText(kare, f"Onay icin '{config.ATIS_TUSU}' basin", (10, kare.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, DURUM_RENK[HAZIR], 2)
    elif durum == ATIS:
        cv2.putText(kare, "ATIS KOMUTU VERILDI", (10, kare.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, DURUM_RENK[ATIS], 3)


# ===================================================================== Ana döngü
def main():
    ap = argparse.ArgumentParser(description="Canlı tespit ve karar modülü")
    ap.add_argument("--kamera", type=int, default=config.KAMERA_INDEKSI, help="kamera indeksi")
    ap.add_argument("--kamera-listele", action="store_true", help="kameraları tara ve çık")
    ap.add_argument("--kamera-test", action="store_true",
                    help="--kamera ile verilen kamerayı modelsiz, tüm modlarda FPS olarak ölç ve çık")
    ap.add_argument("--cihaz-bilgi", action="store_true",
                    help="ekran kartı / CUDA / DirectML durumunu yaz ve çık (kamera, model gerekmez)")
    ap.add_argument("--gpu-id", type=int, help="birden çok GPU varsa hangisi (varsayılan config.GPU_ID)")
    ap.add_argument("--test-mode", action="store_true",
                    help="kamera yerine --video dosyası, o da yoksa sentetik kare kullan")
    ap.add_argument("--video", help="--test-mode ile okunacak video dosyası")
    ap.add_argument("--cihaz", choices=["auto", "cuda", "cpu", "dml"], default=None,
                    help="config.CIHAZ değerini geçersiz kılar")
    ap.add_argument("--model", help="models/ altındaki ağırlık (varsayılan config.MODEL_DOSYASI)")
    ap.add_argument("--imgsz", type=int, help="model giriş boyutu (varsayılan config.GORUNTU_BOYUTU)")
    ap.add_argument("--ates-yok", action="store_true", help="ateş modelini yükleme")
    ap.add_argument("--kaydet", action="store_true", help="video kaydını aç (config'i ezer)")
    ap.add_argument("--ham-kaydet", action="store_true",
                    help="kutusuz ham görüntüyü ham.mp4 olarak kaydet (aynı videoyu sonra başka "
                         "modellerle --test-mode --video ile çalıştırmak için)")
    ap.add_argument("--gosterme", action="store_true", help="pencere açma (ATIŞ tuşu çalışmaz)")
    ap.add_argument("--max-kare", type=int, default=0, help="bu kadar kareden sonra dur (0=sınırsız)")
    args = ap.parse_args()
    if args.imgsz:
        config.GORUNTU_BOYUTU = args.imgsz   # ayarlar.json'a da bu değer yazılır

    if args.gpu_id is not None:
        config.GPU_ID = args.gpu_id
    if args.cihaz_bilgi:
        from dedektor import cihaz_raporu
        cihaz_raporu()
        return 0
    if args.kamera_test:
        kamera_test(args.kamera)
        return 0
    if args.kamera_listele:
        kameralari_listele()
        return 0

    # --- Kaynak
    try:
        if args.test_mode and args.video:
            kaynak = cv2.VideoCapture(args.video)
            if not kaynak.isOpened():
                raise RuntimeError(f"Video dosyası açılamadı: {args.video}")
            kaynak_adi = f"video:{args.video}"
        elif args.test_mode:
            kaynak = SentetikKaynak()
            kaynak_adi = "sentetik"
        else:
            kaynak = kamera_ac(args.kamera)
            kaynak_adi = f"kamera:{args.kamera}"
    except RuntimeError as e:
        print(f"[HATA] {e}")
        return 1
    print(f"[BİLGİ] Kaynak: {kaynak_adi}")

    # --- Model
    try:
        dedektor = Dedektor(cihaz=args.cihaz, model_dosyasi=args.model)
    except (FileNotFoundError, ValueError) as e:
        print(f"[HATA] {e}")
        kaynak.release()
        return 1
    dedektor.isinma()
    ates_dedektoru = None if args.ates_yok else ates_dedektoru_ac(args.cihaz)

    # --- Koşu klasörü ve dosyalar
    zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
    kosu = config.RUNS_KLASORU / zaman
    kosu.mkdir(parents=True, exist_ok=True)
    ayarlar = {k: (str(v) if hasattr(v, "anchor") else v)
               for k, v in vars(config).items() if k.isupper()}
    ayarlar.update(kaynak=kaynak_adi, baslangic=zaman, model=dedektor.bilgi(),
                   ates_model=ates_dedektoru.bilgi() if ates_dedektoru else None,
                   python=sys.version.split()[0], opencv=cv2.__version__)
    (kosu / "ayarlar.json").write_text(json.dumps(ayarlar, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    log_f = open(kosu / "log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["kare_no", "zaman_s", "sinif", "guven", "cikarim_ms",
                  "toplam_kare_ms", "fps", "durum", "ates_cikarim_ms"])
    olay_f = open(kosu / "events.csv", "w", newline="", encoding="utf-8")
    olay_csv = csv.writer(olay_f)
    olay_csv.writerow(["olay", "kare_no", "zaman_s", "sinif", "guven",
                       "seri_baslangic_s", "seriden_gecen_s"])

    def olay_yaz(olay, kare_no, t, tespit, seri_bas):
        gecen = "" if seri_bas is None else f"{t - seri_bas:.3f}"
        olay_csv.writerow([olay, kare_no, f"{t:.3f}",
                           tespit["sinif"] if tespit else "",
                           f"{tespit['guven']:.3f}" if tespit else "",
                           "" if seri_bas is None else f"{seri_bas:.3f}", gecen])
        olay_f.flush()
        print(f"[OLAY] {olay} kare={kare_no} t={t:.3f}s"
              + (f" (seriden {gecen}s)" if gecen else ""))

    karar = KararMantigi(olay_yaz)
    yazici = None
    ham_yazici = None
    kaydet = args.kaydet or config.VIDEO_KAYDET
    goster = not args.gosterme

    print(f"[BİLGİ] Kayıt klasörü: {kosu}")
    print(f"[BİLGİ] Eşik={config.GUVEN_ESIGI}, ardışık kare={config.ARDISIK_KARE}. "
          f"'{config.ATIS_TUSU}'=ATIŞ, '{config.CIKIS_TUSU}'=çıkış")

    son_sureler = deque(maxlen=config.FPS_PENCERE)
    tum_cikarim, tum_toplam, tum_ates = [], [], []
    kare_no = 0
    t_bas = time.perf_counter()
    try:
        while True:
            t_kare = time.perf_counter()
            ok, kare = kaynak.read()
            if not ok or kare is None:
                print("[BİLGİ] Kaynak bitti / kare okunamadı.")
                break
            t = t_kare - t_bas

            tespitler, cikarim_ms = dedektor.infer(kare)
            ates, ates_ms = [], None
            if ates_dedektoru:   # ciz()'den önce: model temiz kareyi görmeli
                try:
                    ates, ates_ms = ates_dedektoru.infer(kare)
                    tum_ates.append(ates_ms)
                except Exception as e:   # ateş yalnız etiket: canlı tespiti sürmeli
                    print(f"[UYARI] Ateş çıkarımı hata verdi ({type(e).__name__}: {e}); "
                          "bu koşuda ateş etiketi kapatıldı.")
                    ates_dedektoru = None
            durum = karar.guncelle(kare_no, t, tespitler)   # ateş karara girmez

            fps_ekran = (len(son_sureler) / sum(son_sureler)) if son_sureler else 0.0
            if args.ham_kaydet:   # ciz() kareyi değiştirdiği için ham kare önce yazılır
                if ham_yazici is None:
                    h, w = kare.shape[:2]
                    ham_yazici = cv2.VideoWriter(str(kosu / "ham.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                                 config.KAYIT_FPS, (w, h))
                ham_yazici.write(kare)
            ciz(kare, tespitler, fps_ekran, durum, karar.ardisik, ates)

            if kaydet:
                if yazici is None:
                    h, w = kare.shape[:2]
                    yazici = cv2.VideoWriter(str(kosu / "kayit.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"),
                                             config.KAYIT_FPS, (w, h))
                yazici.write(kare)

            tus = -1
            if goster:
                cv2.imshow("Tespit", kare)
                tus = cv2.waitKey(1) & 0xFF

            # Kare toplam süresi: okuma + çıkarım + karar + çizim + ekran
            toplam_ms = (time.perf_counter() - t_kare) * 1000.0
            son_sureler.append(toplam_ms / 1000.0)
            fps = 1000.0 / toplam_ms if toplam_ms > 0 else 0.0
            tum_cikarim.append(cikarim_ms)
            tum_toplam.append(toplam_ms)

            ortak = [f"{cikarim_ms:.2f}", f"{toplam_ms:.2f}", f"{fps:.2f}", durum]
            ortak.append("" if ates_ms is None else f"{ates_ms:.2f}")
            if tespitler or ates:
                for d in tespitler + ates:
                    log.writerow([kare_no, f"{t:.3f}", d["sinif"], f"{d['guven']:.4f}"] + ortak)
            else:
                log.writerow([kare_no, f"{t:.3f}", "", ""] + ortak)

            if tus == ord(config.CIKIS_TUSU) or tus == 27:
                break
            if tus == ord(config.ATIS_TUSU):
                karar.atis_iste(kare_no, time.perf_counter() - t_bas)

            kare_no += 1
            if args.max_kare and kare_no >= args.max_kare:
                break
    except KeyboardInterrupt:
        print("[BİLGİ] Ctrl+C ile durduruldu.")
    finally:
        kaynak.release()
        if yazici is not None:
            yazici.release()
        if ham_yazici is not None:
            ham_yazici.release()
        if goster:
            cv2.destroyAllWindows()
        log_f.close()
        olay_f.close()

    # --- Koşu özeti (sadece bu koşuda ölçülen değerler)
    if tum_toplam:
        sure = time.perf_counter() - t_bas
        satirlar = [
            f"Kaynak                 : {kaynak_adi}",
            f"Cihaz                  : {dedektor.cihaz_aciklama} ({dedektor.arka_uc})",
            f"Kare sayısı            : {len(tum_toplam)}",
            f"Toplam süre (s)        : {sure:.2f}",
            f"Ortalama FPS           : {len(tum_toplam) / sure:.2f}",
            f"Çıkarım ms ort/medyan  : {statistics.mean(tum_cikarim):.2f} / "
            f"{statistics.median(tum_cikarim):.2f}",
            f"Kare ms ort/medyan     : {statistics.mean(tum_toplam):.2f} / "
            f"{statistics.median(tum_toplam):.2f}",
        ]
        if tum_ates:
            satirlar.append(f"Ateş çıkarım ms ort/medyan : {statistics.mean(tum_ates):.2f} / "
                            f"{statistics.median(tum_ates):.2f}")
        ozet = "\n".join(satirlar)
        (kosu / "ozet.txt").write_text(ozet + "\n", encoding="utf-8")
        print("\n" + ozet)
    print(f"\n[BİLGİ] Çıktılar: {kosu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
