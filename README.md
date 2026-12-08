# Yangında Mahsur Kalan Canlı Tespiti – Yer Prototipi

TÜBİTAK 2209-A projesi. Logitech C922 Pro (RGB webcam) + YOLOv10 ile canlı tespiti,
ardışık kare tabanlı karar mantığı (BEKLE → HAZIR → operatör onayı → ATIŞ) ve ölçüm kaydı.
İHA ve termal kamera yoktur; ATIŞ komutu donanıma gitmez (yer tutucu fonksiyon).

**Amaç:** orman yangınında mahsur kalan insan ve hayvanları erken tespit ederek arama-kurtarma ve
yangın müdahale çalışmalarını desteklemek. Sistem yalnızca canlı tespiti yapar ve operatör
onayıyla bırakma kararı üretir. Askeri veya hedefleme amaçlı kullanım amaçlanmamıştır ve
desteklenmez.

Rapora yalnızca bu scriptlerle gerçekten ölçülüp `runs/` altına yazılan sayılar girer.

## Klasör yapısı

```
src/config.py      tüm parametreler (eşik, ardışık kare, kamera, cihaz, hedef sınıflar)
src/detect.py      canlı tespit + karar + log
src/eval.py        etiketli test setinden başarı oranı
src/dedektor.py    model yükleme / cihaz seçimi (scriptlerin hepsi bunu kullanır)
src/kiyas.py       CPU / DirectML / CUDA çıkarım süresi karşılaştırması
src/dagit.py       başka bilgisayara taşımak için tek zip üretir (dagitim/)
kur.cmd, calistir.cmd   tek komutla kurulum ve çalıştırma (kur.ps1 arkada)
models/            yolov10n.pt buraya elle konur (git'e girmez)
data/test_seti/    test görüntüleri
data/etiketler/    YOLO formatlı etiketler
runs/              her koşunun çıktıları (git'e girmez)
```

## 1. Kurulum (Windows)

Tek komut; GPU'yu kendisi algılar (NVIDIA varsa CUDA, yoksa AMD/Intel için DirectML, o da yoksa CPU):

```powershell
.\kur.cmd
```

Zorlamak veya önce ne yapacağını görmek için: `.\kur.cmd -Cihaz nvidia|amd|cpu`, `.\kur.cmd -DryRun`.
Kurulum sonunda hangi cihazın seçileceği yazılır; sonradan da bakılabilir:

```powershell
.\calistir.cmd --cihaz-bilgi
```

| Makine | `kur.cmd` ne kurar | Çalışma yolu |
|---|---|---|
| NVIDIA (ör. RTX 3050 dizüstü) | CUDA'lı PyTorch (cu126) + ultralytics | PyTorch CUDA. CUDA görünmezse NVIDIA sürücüsünü güncelleyin |
| AMD/Intel (ör. Ryzen 5 8645HS, Radeon 760M) | ultralytics + `onnxruntime-directml` | ONNX Runtime DirectML; `models/*.onnx` hazır gelir |
| Hiçbiri | CPU torch | CPU |

NVIDIA dizüstülerde iGPU de bulunur; `auto` her zaman NVIDIA'yı seçer. Birden çok GPU varsa ve yanlış
karta düşerse `--gpu-id 1` verin (veya `config.GPU_ID`). Cihaz başlatılamazsa program durmaz, CPU'ya
düşer, uyarıyı yazar ve nedeni `ayarlar.json` içinde `yedege_dusme` alanına kaydeder.

Elle kurulum gerekirse: `requirements-nvidia.txt` / `requirements-amd.txt` / `requirements-cpu.txt`
(NVIDIA'da önce `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`).

- Normal `onnxruntime` paketini **kurmayın**; onnxruntime-directml'in dosyalarını ezer
  (`ImportError: cannot import name 'set_default_logger_callback'`). Bozulursa:
  `pip install --force-reinstall --no-deps onnxruntime-directml`.
  Bu yüzden `config.py` Ultralytics'in otomatik paket kurmasını kapatır (`YOLO_AUTOINSTALL=False`).
- ONNX yolu girişi 640x640 kareye doldurur; PyTorch yolu daha az dolgu kullanır. Bu yüzden
  iki arka ucun kutu ve güven değerleri birebir aynı çıkmaz (sınırdaki tespitler değişebilir).
  Rapordaki her sayı için hangi arka ucun kullanıldığını (`ayarlar.json`) belirtin.
- **Cihaz karşılaştırması (rapor için):** aynı karelerle CPU / DirectML / CUDA süresi, tek komut:
  `python src/kiyas.py --video yol/video.mp4` (video yoksa `--kamera 1`; sentetik kare yalnız hattı dener).
  Çıktı `runs/kiyas_<zaman>/ozet.txt` ve `ozet.csv`; yalnız çıkarım süresini ölçer.

- `yolov10n.pt` dosyasını `models/` klasörüne kopyalayın. Scriptler ağırlık indirmez.
- **Varsayılan model v4** (`models/yolov10s_canli_960_v4.pt`, tek sınıf "canli", 960 giriş; `docs/sonuclar.md`).
  Varsayılan eşik 0,25, ardışık kare 5. Cihaz `auto`: CUDA, yoksa DirectML, yoksa CPU.
  Hazır COCO modeliyle çalışmak için: `python src/detect.py --model yolov10n.pt --imgsz 640`.

- **Ham video kaydı:** `--ham-kaydet` kutusuz görüntüyü `runs/<zaman>/ham.mp4` olarak kaydeder
  (`--kaydet` kutulu kayıttır, modele tekrar verilemez). Aynı videoyu farklı modellerle karşılaştırmak için:
  `python src/detect.py --test-mode --video runs/<zaman>/ham.mp4 --model yolov10n.pt --imgsz 640 --gosterme`.

Program açılışta hangi arka ucun ve cihazın kullanıldığını yazar
(`[BİLGİ] Cihaz : CUDA (...)` / `CPU` / `DirectML (GPU)`); bu bilgi
`runs/<zaman>/ayarlar.json` içine de kaydedilir.

## 2. Kamera indeksini bulma

```powershell
.\calistir.cmd --kamera-listele
```

Uzak masaüstünde (RDP) kamera genelde görünmez; kamerayı yerel oturumda deneyin.
FPS düşük kalıyorsa kamerayı modelsiz, tüm modlarda ölçün: `.\calistir.cmd --kamera-test --kamera 1`
(`runs/kamera_test_<zaman>.csv`).

Görüntü veren indeksler listelenir (dizüstü bilgisayarda dahili kamera genelde 0,
C922 genelde 1). Doğru indeksi `config.py` → `KAMERA_INDEKSI` içine yazın ya da
her seferinde `--kamera 1` verin. Açılışta kameranın **gerçekte** verdiği çözünürlük
yazdırılır; 1280x720 istenip başka değer geliyorsa sürücü desteklemiyordur.
C922'de 720p/30 FPS için `KAMERA_MJPG = True` kalmalıdır.

Kamera açılmazsa program nedenini ve ne yapılacağını yazar (başka program kamerayı
kullanıyor olabilir: Teams, Zoom, Windows Kamera).

## 3. Kamerasız deneme (`python src/detect.py` yerine `.\calistir.cmd` de kullanılabilir)

```powershell
python src/detect.py --test-mode                       # sentetik kareler, 300 kare
python src/detect.py --test-mode --video ornek.mp4     # video dosyasından
```

Sentetik karelerde canlı yoktur, tespit beklenmez; sadece hattın çalıştığını ve
süreleri gösterir. Bu koşular `ayarlar.json` içinde `"kaynak": "sentetik"` / `"video:..."`
olarak işaretlenir; rapordaki canlı kamera ölçümleriyle karıştırmayın.

## 4. Canlı ölçüm alma (detect.py)

```powershell
python src/detect.py --kamera 1
python src/detect.py --kamera 1 --kaydet    # video kaydı da al
```

Ekranda kutular, sınıf, güven, FPS ve durum (BEKLE / HAZIR / ATIS) görünür.

- Hedef sınıf `GUVEN_ESIGI` değerini `ARDISIK_KARE` ardışık karede aşarsa → **HAZIR**
- HAZIR iken **`a`** → **ATIŞ** (log + ekran mesajı; `atis_komutu_gonder()` yer tutucu)
- HAZIR değilken `a` → reddedilir ve `ATIS_REDDEDILDI` olarak kaydedilir
- **`q`** veya ESC → çıkış

Çıktılar `runs/<YYYYMMDD_HHMMSS>/` altında:

| Dosya | İçerik |
|---|---|
| `log.csv` | `kare_no, zaman_s, sinif, guven, cikarim_ms, toplam_kare_ms, fps, durum, ates_cikarim_ms` — her karede her tespit bir satır; tespit yoksa sınıf/güven boş tek satır. `sinif=ates` satırları **canlı değildir** (bölüm 10); canlı sayarken hariç tutun |
| `events.csv` | `HEDEF_GORULDU`, `HAZIR`, `ATIS`, `ATIS_REDDEDILDI`, `HAZIR_IPTAL`, `HEDEF_KAYBOLDU`; `seriden_gecen_s` sütunu olayın, hedefin ilk görüldüğü andan (ardışık serinin başı) itibaren süresidir |
| `ayarlar.json` | koşudaki tüm parametreler, cihaz, sürümler |
| `ozet.txt` | kare sayısı, ortalama FPS, çıkarım ve kare sürelerinin ortalama/medyanı |
| `kayit.mp4` | `--kaydet` veya `VIDEO_KAYDET=True` ise |

Tanımlar:
- `cikarim_ms`: modelin bir kare için ön işleme + çıkarım + son işleme süresi (duvar saati).
- `toplam_kare_ms`: kare okuma + çıkarım + karar + çizim + ekrana basma. Kamera
  30 FPS verdiği için bu değer ~33 ms altına inmez; `fps = 1000 / toplam_kare_ms`.
- **Karar gecikmesi**: `events.csv` içinde `ATIS` satırının `seriden_gecen_s` değeri
  (ilk görülme → ATIŞ komutu; operatör tepki süresini içerir).
  Sistem kısmı: `HAZIR` satırının `seriden_gecen_s` değeri (ilk görülme → HAZIR).
- Isınma çıkarımları (ilk 3) ölçüme dahil değildir, sadece ekrana yazılır.

Önerilen ölçüm protokolü: her koşul (mesafe × ışık) için ayrı koşu alın ve
`runs/` klasör adını bir deftere koşul ile birlikte not edin.

## 5. Test setiyle başarı oranı (eval.py)

1. Görüntüleri `data/test_seti/` altına koşul önekli adlarla koyun:
   `2m_gunisigi_001.jpg`, `5m_los_003.jpg` ... (koşul = son `_` öncesi kısım;
   dosya adlarında Türkçe karakter kullanmamak daha güvenlidir).
2. Etiketleri `data/etiketler/` altına aynı adla `.txt` olarak koyun (YOLO formatı:
   `sinif cx cy w h`, 0–1 normalize). LabelImg / Roboflow YOLO dışa aktarımı uygundur.
   - Sınıf sırası: `data/etiketler/classes.txt` varsa o, yoksa `config.ETIKET_SINIF_ADLARI`
     (`person, cat, dog, horse, cow, sheep, bird`).
   - **Canlı olmayan görüntü için boş `.txt` koyun** → yanlış alarm ölçümüne girer.
   - `.txt` dosyası olmayan görüntü değerlendirmeye alınmaz.
3. Çalıştırın:

```powershell
python src/eval.py
```

Etiket yoksa "Etiket yok" yazar ve hata vermeden çıkar. Çıktılar `runs/eval_<zaman>/`:
`goruntu_sonuclari.csv`, `ozet.csv`, `ozet.txt`, `ayarlar.json`.

Özetteki sütunlar:
- `dogru_tespit_orani` = doğru tespit / gerçek canlı sayısı (IoU ≥ `IOU_ESIGI`, güven ≥ `GUVEN_ESIGI`)
- `kesinlik` = doğru tespit / tüm tahminler
- `yanlis_alarm` = hiçbir etiketle eşleşmeyen tahmin sayısı
- `alarmli_bos_goruntu` = canlı olmayan görüntülerden en az bir alarm verenlerin sayısı
- `ort_cikarim_ms`, `medyan_cikarim_ms`

## 6. Açık veri setleriyle değerlendirme (veri_hazirla.py)

Setlerin kaynakları ve lisansları: [docs/veri_setleri.md](docs/veri_setleri.md).
Orijinal arşivler `data/ham/<set>/`, dönüştürülmüş test seti `data/acik/` altına yazılır
(ikisi de git'e girmez). Her dosyanın orijinali `data/acik/kaynak.csv` içindedir.
Seçim tohumludur (`--tohum 0`); aynı komut aynı görüntüleri seçer.

**ExDark (gece) ve RTTS (pus)** — arşivler `data/ham/exdark/` ve `data/ham/rtts/` altında:

```powershell
python src/veri_hazirla.py exdark rtts
```

**D-Fire (yanlış alarm)** — OneDrive otomatik indirmeye izin vermiyor:
1. https://github.com/gaiasd/DFireDataset sayfasındaki "D-Fire dataset (only images and labels)"
   bağlantısından zip'i tarayıcıyla indirip `data/ham/dfire/` altına koyun.
2. `python src/veri_hazirla.py dfire` → 500 görüntü `data/acik/dfire_kontrol/` klasörüne gelir.
3. Klasörü Explorer'da büyük simgelerle açın, **insan veya hayvan görünen görüntüleri silin**
   (D-Fire'da canlı etiketi yok; bu adım atlanırsa yanlış alarm sayısı yanlış çıkar).
4. `python src/veri_hazirla.py dfire-onayla` → kalanlar boş etiketle test setine eklenir.

**ForestPersons (orman)** — erişim sözleşmeli:
1. https://huggingface.co/datasets/etri/ForestPersons sayfasında sözleşmeyi kendiniz kabul edin.
2. `pip install huggingface_hub`, ardından `hf auth login` (token'ı siz girersiniz).
3. `python src/veri_hazirla.py forestpersons-indir` → sadece etiketler + 500 test görüntüsü iner.

Ölçüm:

```powershell
python src/eval.py --test-seti data/acik/test_seti --etiketler data/acik/etiketler --ad acik
```

Koşullar dosya adından gelir: `exdark_<ışık tipi>`, `rtts_pus`, `dfire_<duman|ates|yok>`,
`forestpersons_gorunurluk<20|40|70|100>`.
Bilinen etiket kusuru: RTTS'de araç içindeki insanlar çoğunlukla etiketsizdir; model onları
bulursa yanlış alarm sayılır.

`--egitim` bayrağı, test için seçilmeyen görüntülerden `data/egitim/` altına eğitim seti yazar
(ExDark'ta yazarların train/val bölümü). Bu setlerde horse/cow/sheep/bird örneği yoktur;
yalnız bunlarla ince ayar o sınıfları unutturabilir.

## 7. İnce ayar eğitimi (train.py, opsiyonel)

Hazır COCO modeli hedef sınıfları zaten tanır; önce onunla ölçüm alın. Belirli
koşullarda (duman, loş ışık, uzak mesafe) başarı düşük kalırsa kendi verinizle ince ayar yapın:

```
data/egitim/images/train/*.jpg   data/egitim/labels/train/*.txt
data/egitim/images/val/*.jpg     data/egitim/labels/val/*.txt
```

```powershell
python src/train.py
```

Çıktılar `runs/egitim/<zaman>/` altına, en iyi ağırlık `models/yolov10n_ince.pt` olarak
yazılır. Kullanmak için `config.MODEL_DOSYASI = "yolov10n_ince.pt"`, ardından `eval.py`
ile hazır modelle aynı test setinde karşılaştırın. **Test seti görüntülerini eğitime koymayın.**
Windows'ta AMD GPU ile eğitim yapılamaz; NVIDIA yoksa eğitim CPU'da (yavaş) çalışır.
Hattı denemek için: `python src/train.py --epok 1 --oran 0.02` (sonuç models/'a kopyalanmaz).

### Colab ile eğitim (önerilen)

1. Eğitim setini hazırla (test seti aynı tohumla aynı kalır):
   ```powershell
   python src/veri_hazirla.py exdark rtts --egitim
   ```
   ```powershell
   python src/veri_hazirla.py coco
   ```
   `coco`, her hedef sınıftan 300 COCO train2017 görüntüsü ekler (`--coco-sinif`); böylece
   ince ayar at/inek/koyun/kuş gibi sınıfları unutturmaz. Sadece seçilen görüntüler iner.
2. Paketle: `python src/paketle.py` → proje kökünde `colab_paket.zip`
3. Zip'i Google Drive'da **Sürücüm** köküne yükle (paylaşma: ExDark yeniden dağıtılamaz).
4. Colab'da `notebooks/egitim_colab.ipynb`'yi aç (*Dosya → Not defteri yükle*), T4 GPU seç,
   hücreleri sırayla çalıştır.
5. İnen `sonuc_egitim.zip` içindeki `models/yolov10n_ince.pt`'yi yereldeki `models/`'a koy,
   `runs/...` klasörünü de `runs/` altına aç (eğitim grafikleri ve results.csv rapor için).
6. Karşılaştır (aynı test seti, aynı cihaz):
   ```powershell
   python src/eval.py --test-seti data/acik/test_seti --etiketler data/acik/etiketler --ad ince --model yolov10n_ince.pt
   ```
   Sonucu `--model` vermeden alınan (hazır model) ölçümle karşılaştırın. Canlıda da
   `python src/detect.py --model yolov10n_ince.pt` kullanılabilir; kalıcı yapmak için
   `config.MODEL_DOSYASI`. DirectML için ONNX dosyası, .pt daha yeniyse otomatik yeniden üretilir.

Not: Eğitim etiketleri COCO'nun 80 sınıflık numaralarıyla yazılır (`data/egitim/classes.txt`).
7 sınıflı etiketle eğitimde Ultralytics sınıflandırma katmanını rastgele başlatıyor; 1 epok
denemesinde doğrulama mAP50 0.003 çıktı. 80 sınıflı düzende tüm ağırlıklar aktarılıyor ve
aynı denemede 0.67 çıktı (CPU, verinin %2'si, 1 epok — sadece hattın doğrulaması).

---

`SINIF_SIKI_ESLESME = False` yapılırsa sınıf karışıklığı (ör. kedi→köpek) hata sayılmaz;
kurtarma açısından "canlı var" demek yeterliyse bu ayarla da ölçüp ikisini ayrı raporlayın.

## 8. eval.py ek seçenekleri ve sonuçlar

`eval.py` tek çıkarımla birden çok eşik ölçebilir ve kaynağa göre özet verir:

```powershell
python src/eval.py --test-seti data/acik/test_seti --etiketler data/acik/etiketler --esikler 0.10,0.25,0.50 --canli --imgsz 960 --model yolov10s_canli_960_v4.pt --cihaz cpu --ad v4_960_cpu
```

- `--esikler`: virgülle ayrılmış güven eşikleri (çıkarım bir kez yapılır).
- `--canli`: tüm hedef sınıfları tek "canlı" sınıfı sayar (tek sınıflı modeller için).
- `--imgsz`: modelin giriş boyutu (DirectML'de farklı boyutta ayrı ONNX üretilir).
- Özette `KAYNAK:` satırları (exdark, rtts, forestpersons, dfire) ve D-Fire için `alarm_orani_bos` var.

Ölçülen sonuçlar: `docs/sonuclar.md`. v4 için D-Fire negatif adayları: `python src/dfire_negatif.py`
(Ayrıntı: dosya başındaki açıklama; adaylar elle kontrol edilmeli.)

## 9. Başka bilgisayara taşıma

```powershell
python src/dagit.py
```

`dagitim/yangin-tespiti_<tarih>.zip` oluşur (kod, v4 model + hazır ONNX, betikler, README; veri ve `runs/`
yok). Hedefte zip'i açın, `kur.cmd` çalıştırın, sonra `calistir.cmd --cihaz-bilgi` ve
`calistir.cmd --test-mode --gosterme --max-kare 100` ile hattı doğrulayın. Ağırlıklar ForestPersons
(CC BY-NC-SA 4.0) dahil setlerle eğitildiği için zip'i herkese açık paylaşmayın.

## 10. Ateş etiketleme

`models/yolov10n_ates.pt` varsa `detect.py` alevi kırmızı `ates` kutusuyla etiketler. Bu yalnız
etikettir: **HAZIR/ATIŞ kararı yine sadece canlı tespitine bakar**. Dosya yoksa uyarı yazılır ve
program eskisi gibi çalışır; `--ates-yok` ile de kapatılır. Eşik `config.ATES_GUVEN_ESIGI`.
`log.csv` içinde ateş tespitleri `sinif=ates` satırıdır; `ates_cikarim_ms` ateş modelinin süresidir.

Test seti (yalnız D-Fire'ın test bölümü) ve ölçüm:

```powershell
python src/ates_veri.py
```

```powershell
python src/eval.py --hedef ates --test-seti data/ates/test_seti --etiketler data/ates/etiketler --esikler 0.10,0.25,0.50 --ad ates
```

Ateş ölçümünde "boş görüntü" = ateş kutusu olmayan görüntü (yalnız dumanlı olanlar dahil).

## Lisans

Kod MIT lisansıyla yayımlanmıştır (`LICENSE`). Veri setleri ve model ağırlıkları bu depoda
**yoktur**; her veri seti kendi lisansına ve kullanım şartlarına tabidir
(bkz. [docs/veri_setleri.md](docs/veri_setleri.md)). Özellikle ExDark görüntüleri yeniden
dağıtılamaz, ForestPersons CC BY-NC-SA 4.0'dır ve askeri/hedefleme kullanımını yasaklar.
Eğitilmiş ağırlıkları paylaşmadan önce eğitimde kullanılan setlerin lisanslarını kontrol edin.
