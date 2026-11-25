# -*- coding: utf-8 -*-
"""
Tüm parametreler tek yerde. detect.py ve eval.py buradan okur.
Bir ölçüm koşusunda kullanılan değerler runs/<zaman>/ayarlar.json içine de yazılır,
böylece rapordaki her sayının hangi ayarla alındığı sonradan görülebilir.
"""
from pathlib import Path

# ---------------------------------------------------------------- Klasörler
KOK = Path(__file__).resolve().parent.parent      # proje kök klasörü
MODEL_KLASORU = KOK / "models"
RUNS_KLASORU = KOK / "runs"
TEST_SETI_KLASORU = KOK / "data" / "test_seti"
ETIKET_KLASORU = KOK / "data" / "etiketler"

# ---------------------------------------------------------------- Model
MODEL_DOSYASI = "yolov10n.pt"        # models/ altında olmalı (elle konur, indirilmez)
GORUNTU_BOYUTU = 640                 # modelin giriş boyutu (imgsz)

# Cihaz: "auto" -> CUDA varsa CUDA, yoksa CPU
#        "cuda" / "cpu" -> zorla
#        "dml"  -> AMD/Intel GPU için ONNX Runtime DirectML (onnxruntime-directml gerekir);
#                  kullanılamazsa CPU'ya düşer
CIHAZ = "auto"
YARIM_HASSASIYET = False             # sadece CUDA'da FP16; varsayılan kapalı (FP32)

# ---------------------------------------------------------------- Hedef sınıflar
# COCO sınıf adları (yolov10n.pt COCO ile eğitilmiştir)
HEDEF_SINIFLAR = ["person", "cat", "dog", "horse", "cow", "sheep", "bird"]

# ---------------------------------------------------------------- Karar mantığı
GUVEN_ESIGI = 0.50          # hedef bu güvenin üstündeyse "görüldü" sayılır
ARDISIK_KARE = 5            # bu kadar ardışık karede görülürse durum HAZIR olur
MIN_LOG_GUVEN = 0.25        # bunun altındaki tespitler hiç alınmaz (log + ekran alt sınırı)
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
