# -*- coding: utf-8 -*-
"""
Tüm parametreler tek yerde. detect.py ve eval.py buradan okur.
Bir ölçüm koşusunda kullanılan değerler runs/<zaman>/ayarlar.json içine de yazılır,
böylece rapordaki her sayının hangi ayarla alındığı sonradan görülebilir.
"""
import os
from pathlib import Path

# Ultralytics'in eksik paketleri kendi kendine pip ile kurmasını kapat: ONNX dışa
# aktarımında normal 'onnxruntime' kurup onnxruntime-directml'i bozuyor (ölçüldü).
# Her script config'i ultralytics'ten önce içe aktardığı için burada ayarlanır.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

# ---------------------------------------------------------------- Klasörler
KOK = Path(__file__).resolve().parent.parent      # proje kök klasörü
MODEL_KLASORU = KOK / "models"
RUNS_KLASORU = KOK / "runs"
TEST_SETI_KLASORU = KOK / "data" / "test_seti"
ETIKET_KLASORU = KOK / "data" / "etiketler"

# ---------------------------------------------------------------- Model
MODEL_DOSYASI = "yolov10s_canli_960_v4.pt"   # models/ altında olmalı (elle konur, indirilmez)
# v4: yolov10s, tek sınıf "canli", 960 girişle eğitildi (docs/sonuclar.md). Hazır COCO modeline
# dönmek için: --model yolov10n.pt --imgsz 640 (detect.py) veya buradaki iki satırı değiştirin.
GORUNTU_BOYUTU = 960                 # modelin giriş boyutu (imgsz); eğitimdekiyle aynı olmalı

# Cihaz: "auto" -> CUDA varsa CUDA; yoksa DirectML (onnxruntime-directml kuruluysa); yoksa CPU
#        "cuda" / "cpu" -> zorla
#        "dml"  -> AMD/Intel GPU için ONNX Runtime DirectML (onnxruntime-directml gerekir);
#                  kullanılamazsa CPU'ya düşer
CIHAZ = "auto"
GPU_ID = 0                           # birden çok GPU varsa hangisi (CUDA ve DirectML için); --gpu-id ile de verilir
YARIM_HASSASIYET = False             # sadece CUDA'da FP16; varsayılan kapalı (FP32)

# ---------------------------------------------------------------- Ateş modeli
# Canlı modelinin yanında yalnız ETİKETLEMEK için çalışır; HAZIR/ATIŞ kararına girmez.
# models/ altında dosya yoksa program yalnız canlı tespitiyle çalışır (--ates-yok ile de kapanır).
ATES_MODEL_DOSYASI = "yolov10n_ates.pt"
ATES_GORUNTU_BOYUTU = 640
ATES_GUVEN_ESIGI = 0.25      # ekranda "ates" kutusu çizme eşiği

# ---------------------------------------------------------------- Hedef sınıflar
# COCO sınıf adları (yolov10n.pt COCO ile eğitilmiştir). Tek sınıflı modelde ("canli")
# bu liste yok sayılır; modelin tek sınıfı hedef olur.
HEDEF_SINIFLAR = ["person", "cat", "dog", "horse", "cow", "sheep", "bird"]

# ---------------------------------------------------------------- Karar mantığı
GUVEN_ESIGI = 0.25          # hedef bu güvenin üstündeyse "görüldü" sayılır (v4 için varsayılan; 0,10/0,25/0,50 sonuçları docs/sonuclar.md'de)
ARDISIK_KARE = 5            # bu kadar ardışık karede görülürse durum HAZIR olur
MIN_LOG_GUVEN = 0.10        # bunun altındaki tespitler hiç alınmaz (log + ekran alt sınırı)
ATIS_TUSU = "a"             # HAZIR iken operatör onayı
CIKIS_TUSU = "q"
ATIS_GOSTERIM_S = 1.5       # ATIŞ mesajının ekranda kalma süresi (s)

# ---------------------------------------------------------------- Kamera
KAMERA_INDEKSI = 0          # C922 genelde 0 veya 1; README'deki --kamera-listele ile bulun
KAMERA_GENISLIK = 1280
KAMERA_YUKSEKLIK = 720
KAMERA_FPS = 30
KAMERA_MJPG = True          # C922 720p'de 30 FPS için MJPG gerekir (YUY2'de ~10 FPS)

# ---------------------------------------------------------------- Kayıt / ekran
VIDEO_KAYDET = False        # True ise runs/<zaman>/kayit.mp4 yazılır (kutular çizili)
KAYIT_FPS = 30              # kayıt dosyasının FPS etiketi
FPS_PENCERE = 30            # ekrandaki FPS kaç karenin ortalaması

# ---------------------------------------------------------------- Değerlendirme (eval.py)
IOU_ESIGI = 0.50            # tahmin kutusu ile etiket kutusu eşleşme eşiği
SINIF_SIKI_ESLESME = True   # True: sınıf da aynı olmalı; False: herhangi hedef sınıf yeter
# Etiket dosyalarındaki sınıf numarası -> sınıf adı.
# data/etiketler/classes.txt varsa (LabelImg yazar) oradaki sıra kullanılır, yoksa bu liste.
ETIKET_SINIF_ADLARI = ["person", "cat", "dog", "horse", "cow", "sheep", "bird"]
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------------------------------------------------------- Eğitim (train.py)
# Yapı: data/egitim/images/{train,val}/*.jpg ve data/egitim/labels/{train,val}/*.txt
# Sınıf numaraları ETIKET_SINIF_ADLARI sırasıyla (veya data/egitim/classes.txt).
EGITIM_KLASORU = KOK / "data" / "egitim"
EGITIM_TABAN_MODEL = "yolov10n.pt"       # models/ altından; COCO ağırlıklarından ince ayar
EGITIM_CIKTI_MODEL = "yolov10n_ince.pt"  # en iyi ağırlık models/ altına bu adla kopyalanır
EPOK = 50
BATCH = 8
SABIR = 15                # val iyileşmezse bu kadar epok sonra dur
EGITIM_WORKERS = 2        # Windows'ta düşük tutun
