# Kaynağı belli açık veri setleri

Araştırma tarihi: 2026-11-25. Sadece hakemli yayını veya kurumsal kaynağı olan setler
alındı. "Doğrulanmadı" yazan alanlar indirmeden önce orijinal sayfadan kontrol edilmeli.
Roboflow/Kaggle kopyaları **orijinal kaynak değildir**; lisans ve etiket kalitesi için
her zaman yazarların kendi yayınına gidin.

## Rapor için önemli not

Bu setlerle alınan sonuçlar **"açık veri seti üzerinde değerlendirme"** olarak raporlanmalı,
C922 ile yerde doğrulama yerine geçmez. Görüş açısı (havadan / yerden), çözünürlük ve
sınıflar setten sete farklıdır; her sonuçta hangi set ve hangi alt küme kullanıldığı yazılmalı.
Hazır yolov10n COCO ile eğitildiği için **COCO görüntüleriyle test etmek** başarıyı şişirebilir
(val2017 eğitimde yok ama aynı dağılımdan); asıl değerli olan aşağıdaki zor koşul setleridir.

## Proje koşullarına göre öneri

| Proje koşulu | Önerilen set | Neden |
|---|---|---|
| Duman / pus | **RTTS** | Gerçek puslu görüntülerde `person` kutuları |
| Gece / loş ışık | **ExDark** | 10 farklı düşük ışık koşulu; People, Dog, Cat |
| Orman, bitki örtüsü arkasında insan | **ForestPersons** | Yerden ve alçak irtifadan, örtülme etiketli; C922 bakış açısına en yakın |
| Havadan arama-kurtarma (gelecekteki İHA) | **HERIDAL**, **SARD** | Gerçek SAR senaryoları |
| Havadan hayvan | **WAID** | Koyun, sığır (COCO'da da var) + 4 yabani tür |
| Yerden hayvan, gece kızılötesi | **Caltech Camera Traps (LILA)** | Doğal ortam, gece, kısmi görünürlük |
| Yanlış alarm (ateş/duman var, canlı yok) | **D-Fire** | Canlı olmayan yangın sahneleri ile alarm sayısı ölçülür |

İlk adım için en verimli 4'lü: **RTTS + ExDark + ForestPersons (val) + D-Fire**.
Bunlar eval.py'deki koşul önekleriyle doğrudan eşleşir (`duman_`, `gece_`, `orman_`, `yangin_negatif_`).

## İndirme durumu (2026-11-27)

| Set | Durum | Kaynak |
|---|---|---|
| ExDark | İndirildi, 500 test görüntüsü hazır | Yazarların Google Drive bağlantısı (repo `Dataset/README.md`), 1,49 GB + 5 MB etiket |
| RTTS | İndirildi, 500 test görüntüsü hazır | RESIDE-β sayfasındaki bağlantı → utexas.box.com, `RTTS.zip` 1,07 GB |
| D-Fire | Elle indirildi (2026-11-27), 461 negatif test görüntüsü hazır | OneDrive (elle); 500 adaydan 39u insan içerdiği/şüpheli olduğu için elle çıkarıldı, kalanı kullanıcı da kontrol etti |
| ForestPersons | İndirildi (2026-11-27), 500 test + 2000 eğitim görüntüsü | Hugging Face (sözleşme kullanıcı tarafından kabul edildi); sadece etiketler + seçilen görüntüler indi (1,2 GB). Train/val/test farklı video klasörlerinden (ortak klasör 0) |

## Setler

### RTTS (RESIDE) — pus / duman benzeri görüş
- Kaynak: Li vd., "Benchmarking Single Image Dehazing and Beyond", IEEE TIP 2019 — https://sites.google.com/view/reside-dehaze-datasets
- İçerik: 4.322 etiketli gerçek puslu görüntü; sınıflar person, bicycle, car, bus, motorbike
- Format: PASCAL VOC (XML) → `veri_hazirla.py` YOLO'ya çevirir (sadece person)
- İndirme: RESIDE-β sayfasındaki bağlantı (Texas Üniv. Box hesabı); resmi sayfa artık güncellenmiyor
- Lisans: yayınlanmış lisans metni yok (akademik kullanım yaygın) — raporda kaynak gösterilmeli
- Bilinen kusur: araç içindeki insanlar çoğunlukla etiketsiz
- Not: Çoğunlukla trafik sahnesi; orman yangını dumanı değil ama görüş bozulmasının gerçek örneği

### ExDark — düşük ışık
- Kaynak: Loh & Chan, "Getting to Know Low-light Images with The Exclusively Dark Dataset", CVIU 2019 — https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
- İçerik: 7.363 görüntü, 12 sınıf, 23.710 kutu (7.460 People); 10 ışık koşulu
- Lisans: kod BSD-3; **etiketler "ExDark Dataset Research Use Terms" (1 Ekim 2026)**: ticari
  olmayan akademik araştırma, eğitim ve değerlendirme serbest; yeniden dağıtım yasak;
  şirket destekli projelerde yazılı izin gerekir. Görüntülerin kendisi üçüncü taraf haklarına tabi.
  → TÜBİTAK 2209-A (lisans öğrencisi araştırması) bu kapsama girer; görüntüleri raporda/depoda
  yayımlamayın, sadece metrikleri raporlayın.
- Format: `l t w h` piksel metin dosyaları → `veri_hazirla.py` YOLO'ya çevirir
- Sınıflar (teyit edildi): People 609, Cat 735, Dog 801 görüntü (+9 nesne sınıfı)
- Ayrım: yazarların `imageclasslist.txt` dosyası; test görüntüleri yazarların test bölümünden

### ForestPersons — orman içinde kayıp insan
- Kaynak: ETRI, ICLR 2026 — https://arxiv.org/abs/2603.02541, https://huggingface.co/datasets/etri/ForestPersons
- İçerik: 96.482 görüntü, 204.078 kişi; her kutuda poz ve görünürlük (örtülme) etiketi
- Lisans: CC BY-NC-SA 4.0 (ticari olmayan araştırma); erişim için Hugging Face'te sözleşme
  kabulü gerekir. Sözleşme askeri/hedefleme kullanımını yasaklar, arama-kurtarma ve afet
  yardımını açıkça serbest bırakır.
- Format: COCO JSON (`annotations.zip`), resmi train/val/test ayrımı; görünürlük `attributes.visibility_level` (20/40/70/100)
- Not: Büyük; `veri_hazirla.py forestpersons-indir` sadece gereken görüntüleri indirir

### HERIDAL — havadan arama-kurtarma
- Kaynak: Božić-Štulić, Marušić, Gotovac (Split Üniv.); AIR çalışmasının VOC dönüşümü: https://zenodo.org/records/5662351
- İçerik: yüksek çözünürlüklü İHA görüntüleri, 40–65 m irtifa, 3.229 kişi etiketi
- Lisans: CC BY 3.0 (Aalto Üniv. portalı; Zenodo sayfasından teyit edin)
- Not: Kişiler çok küçük; 640 girişte yolov10n'nin zorlanması beklenir

### SARD — havadan yaralı/yorgun insan
- Kaynak: Sambolek & Ivašić-Kos (Rijeka Üniv.), IEEE DataPort, DOI 10.21227/ahxm-k331
- İçerik: 1.981 kare; duran, yürüyen, koşan, oturan, **yatan** insan; Corr eki sis/kar/bulanıklık içerir
- Lisans: doğrulanmadı; IEEE DataPort hesabı gerekebilir
- Not: Poz sınıfları tek `person` sınıfına indirgenmeli

### WiSARD — havadan arama-kurtarma (RGB + termal)
- Kaynak: Broyles, Hayner, Leung, IROS 2022 (Washington Üniv.) — https://sites.google.com/uw.edu/wisard/
- İçerik: 33.786 RGB + 22.156 termal etiketli görüntü; tam paket 40,5 GB, örnek ~1 GB
- Lisans: doğrulanmadı
- Not: Projede termal kamera olmadığı için sadece RGB kısmı ilgili; çok büyük

### WAID — havadan yaban hayatı
- Kaynak: Mou vd., Applied Sciences 13(18):10397, 2023
- İçerik: 14.375 İHA görüntüsü; sheep, cattle, seal, camel, kiang, zebra
- Lisans / orijinal indirme yeri: doğrulanmadı (makalenin "Data Availability" bölümüne bakın;
  Roboflow kopyası CC BY 4.0 ama üçüncü taraf)
- Not: Sadece sheep ve cattle(=cow) COCO sınıflarıyla eşleşir

### Caltech Camera Traps (LILA BC) — yerden hayvan, gece
- Kaynak: Beery vd., "Recognition in Terra Incognita", ECCV 2018 — https://lila.science
- İçerik: kutulu alt küme 57.864 görüntü, 20 konum; gece kızılötesi kareler dahil
- Lisans: Community Data License Agreement (CDLA-Permissive)
- Format: COCO Camera Traps JSON → YOLO'ya dönüştürme gerekir
- Not: Türler Kuzey Amerika'ya ait; COCO sınıflarına eşleme gerekir (örn. dog, cat, bird)

### D-Fire — yangın ve duman (yanlış alarm testi)
- Kaynak: Venâncio vd. (GAIA), Neural Computing and Applications 2022 — https://github.com/gaiasd/DFireDataset
- İçerik: 21.000+ görüntü, 14.692 ateş + 11.865 duman kutusu, 9.838 ateş/duman olmayan görüntü; YOLO formatı
- Lisans: **CC0 1.0** (repo'daki LICENSE dosyası okundu; GitHub "other" gösteriyor ama metin CC0)
- Sınıflar: 0 = smoke, 1 = fire (README yazmıyor; örnek görüntülerle doğrulandı 2026-11-27)
- Not: Ateş/duman etiketi var ama **canlı etiketi yok**. Yanlış alarm testi için görüntülere
  boş etiket koymadan önce içlerinde insan/hayvan olmadığı elle kontrol edilmeli.

### COCO / Open Images (kontrol grubu)
- COCO 2017 val: hazır modelin "normal koşul" başarısı için referans; Ultralytics ile hazır gelir.
- Open Images V7: FiftyOne ile sınıf bazında alt küme indirilebilir; lisans FiftyOne sayfasında
  CC BY 2.0 olarak geçiyor (Google'ın resmi sayfasından teyit edin).

## Kaynaklar
- RESIDE / RTTS: https://sites.google.com/view/reside-dehaze-datasets, https://arxiv.org/pdf/1712.04143
- ExDark: https://github.com/cs-chan/Exclusively-Dark-Image-Dataset, https://arxiv.org/abs/1805.11227
- ForestPersons: https://arxiv.org/abs/2603.02541
- HERIDAL (AIR VOC): https://zenodo.org/records/5662351, https://research.aalto.fi/en/datasets/heridal-dataset-in-keras-retinanet-pascal-voc-format/
- SARD: https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard
- WiSARD: https://sites.google.com/uw.edu/wisard/, https://arxiv.org/abs/2309.04453
- WAID: https://mdpi.com/2076-3417/13/18/10397
- Caltech Camera Traps: https://beerys.github.io/CaltechCameraTraps
- D-Fire: https://gaiasd.github.io/DFireDataset
- Open Images V7: https://docs.voxel51.com/dataset_zoo/datasets/open_images_v7.html
