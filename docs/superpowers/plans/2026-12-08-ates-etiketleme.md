# Ateş Etiketleme Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Kamerada alev görününce ekranda ve logda `ates` olarak etiketlemek; atış mantığı aynı kalır.

**Architecture:** Canlı modelinin yanında ayrı bir yolov10n ateş modeli çalışır. `Dedektor` giriş boyutu ve hedef sınıfı parametre alır; `detect.py` ikinci bir örnek açar. Ateş tespitleri `KararMantigi`'ne hiç verilmez.

**Tech Stack:** Python, Ultralytics (eğitim ve CUDA/CPU), ONNX Runtime DirectML (AMD), OpenCV, `unittest` (yeni bağımlılık yok).

**Spec:** `docs/superpowers/specs/2026-12-08-ates-tespiti-design.md`

## Global Constraints

- Atış mantığı değişmez: HAZIR/ATIŞ yalnız `canli` tespitine bakar, `events.csv` aynı kalır.
- v4 canlı modeli yeniden eğitilmez; ateş ayarları verilmeyince `Dedektor` eskisi gibi davranır.
- Yalnız gerçekten ölçülen sayılar yazılır.
- Yeni bağımlılık yok. Kod sade, Türkçe yorumlu; her script tek komutla çalışır.
- Scriptler ağırlık indirmez.
- `config.py`: `ATES_MODEL_DOSYASI = "yolov10n_ates.pt"`, `ATES_GORUNTU_BOYUTU = 640`, `ATES_GUVEN_ESIGI = 0.25`.
- Sınıf adları: `0 = duman`, `1 = ates`. Ekranda yalnız `ates` gösterilir.
- Testler: `.venv\Scripts\python.exe -m unittest discover -s tests -v`

## Review Focus

1. Ateş modeli dosyası yok → uyarı basılır, program yalnız canlı tespitiyle çalışır (Görev 2).
2. Ateş var, canlı yok → durum BEKLE kalır, olay yazılmaz (Görev 2).
3. Ateş yuvasına yanlış model konmuş (`ates` sınıfı yok) → uyarı, program durmaz (Görev 1 ve 2).
4. Ateş modeli, üzerine yazı çizilmiş kareyi görmemeli (Görev 2).
5. `--ates-yok` → ateş modeli hiç yüklenmez (Görev 2).

---

### Görev 0: Dal aç, bekleyen değişiklikleri ayır

Çalışma ağacında kurulum/DirectML işine ait commit'lenmemiş değişiklikler var
(`dedektor.py`, `detect.py`, `config.py`, `eval.py`, `README.md`, `kur.*` vb.). Bu plan aynı
dosyalara dokunuyor.

- [ ] `git switch -c ates-tespiti`
- [ ] `git status` çıktısını kontrol et; mevcut değişiklikleri ayrı bir commit yap
      ("kurulum betikleri, DirectML yedeği, kıyas ve dağıtım"). Push yok.

---

### Görev 1: Dedektor parametreleri

**Files:**
- Modify: `src/config.py`, `src/dedektor.py`
- Test: `tests/test_ates.py` (yeni; `src/` `sys.path`'e eklenir)

**Interfaces:**
- Produces: `Dedektor(cihaz=None, min_guven=None, model_dosyasi=None, imgsz=None, hedefler=None)`.
  `imgsz` → `self.imgsz` (varsayılan `config.GORUNTU_BOYUTU`); `hedefler: list[str] | None`.
  `config.ATES_MODEL_DOSYASI`, `ATES_GORUNTU_BOYUTU`, `ATES_GUVEN_ESIGI`.

- [ ] **Step 1: Testleri yaz** (`models/yolov10n.pt` yoksa sınıf atlanır)

```python
def test_hedef_ve_boyut_parametresi(self):
    d = Dedektor(cihaz="cpu", model_dosyasi="yolov10n.pt", imgsz=320, hedefler=["person"])
    self.assertEqual(d.hedef_idler, [0])
    self.assertEqual(d.imgsz, 320)

def test_hedef_modelde_yoksa_hata(self):
    with self.assertRaises(ValueError):
        Dedektor(cihaz="cpu", model_dosyasi="yolov10n.pt", hedefler=["ates"])

def test_varsayilan_davranis_ayni(self):
    d = Dedektor(cihaz="cpu", model_dosyasi="yolov10n.pt")
    self.assertEqual(d.imgsz, config.GORUNTU_BOYUTU)
    self.assertEqual(len(d.hedef_idler), len(config.HEDEF_SINIFLAR))
```

- [ ] **Step 2:** Testleri çalıştır. Beklenen: FAIL (`unexpected keyword argument 'imgsz'`).
- [ ] **Step 3:** Parametreleri ekle. `dedektor.py` içindeki tüm `config.GORUNTU_BOYUTU`
      kullanımları `self.imgsz` olur. `hedefler` verilmişse tek sınıflı model kısayolu
      uygulanmaz (canlı modeli ateş yuvasına konursa `ValueError`). `bilgi()` çıktısına `imgsz` ekle.
      `config.py`'ye üç `ATES_*` sabiti.
- [ ] **Step 4:** Testleri çalıştır. Beklenen: PASS.
- [ ] **Step 5:** Commit: `Dedektor: giriş boyutu ve hedef sınıf parametresi; ateş ayarları`

---

### Görev 2: Canlı tespitte ateş etiketi

**Files:**
- Modify: `src/detect.py`
- Test: `tests/test_ates.py`

**Interfaces:**
- Consumes: Görev 1.
- Produces: `ates_dedektoru_ac(cihaz) -> Dedektor | None`; `--ates-yok` bayrağı;
  `ciz(kare, tespitler, fps, durum, ardisik, ates=())`.

- [ ] **Step 1: Testleri yaz.** `detect.Dedektor` sahte bir sınıfla değiştirilir
      (`infer`, `isinma`, `bilgi`, `cihaz_aciklama`, `arka_uc`): `hedefler == ["ates"]` ise
      0,9 güvenli tek `ates` kutusu döner ve aldığı karenin kopyasını saklar, değilse boş döner.
      `config.RUNS_KLASORU` ve `MODEL_KLASORU` geçici klasör olur; `detect.main()`
      `--test-mode --gosterme --max-kare 8` ile çalıştırılır.

```python
def test_ates_loglanir_ama_atis_mantigina_girmez(self):
    log, olaylar = self.kos()                       # ateş model dosyası var
    self.assertEqual({s["sinif"] for s in log}, {"ates"})
    self.assertEqual({s["durum"] for s in log}, {"BEKLE"})
    self.assertIn("ates_cikarim_ms", log[0])
    self.assertEqual(olaylar, [])

def test_ates_modeli_temiz_kare_gorur(self):
    self.kos()
    self.assertTrue(self.sahte_ates.kare[:75, :430].any())   # siyah bilgi paneli çizilmemiş

def test_model_dosyasi_yoksa_canli_calisir(self):
    log, _ = self.kos(model_var=False)
    self.assertEqual(len(log), 8)
    self.assertEqual({s["sinif"] for s in log}, {""})

def test_yanlis_model_programi_durdurmaz(self):     # sahte sınıf ateş için ValueError atar
    log, _ = self.kos(hata=ValueError("sınıf yok"))
    self.assertEqual(len(log), 8)

def test_ates_yok_bayragi(self):
    self.kos(ek=["--ates-yok"])
    self.assertIsNone(self.sahte_ates)
```

- [ ] **Step 2:** Testleri çalıştır. Beklenen: FAIL.
- [ ] **Step 3:** Uygula:
  - `ates_dedektoru_ac`: dosya yoksa veya yükleme hata verirse `[UYARI]` basıp `None`.
    `model_dosyasi=ATES_MODEL_DOSYASI, imgsz=ATES_GORUNTU_BOYUTU, hedefler=["ates"]`; açılınca `isinma()`.
  - Döngüde ateş çıkarımı `ciz()`'den **önce**; `karar.guncelle` yalnız canlı listesini alır.
  - Log: başlığın sonuna `ates_cikarim_ms` (ateş kapalıysa boş). Ateş tespitleri
    `MIN_LOG_GUVEN` üstünde ayrı satır; ekranda yalnız `ATES_GUVEN_ESIGI` üstü, kırmızı
    `(0, 0, 255)`, `ates 0.90`.
  - `ayarlar.json`: `ates_model` (`bilgi()` veya `null`). `ozet.txt`: ateş açıksa
    `Ateş çıkarım ms ort/medyan` satırı. Dosya başı açıklamasını güncelle.
- [ ] **Step 4:** Testleri çalıştır. Beklenen: PASS. Ayrıca
      `.venv\Scripts\python.exe src\detect.py --test-mode --gosterme --max-kare 30` hatasız
      biter ve (model henüz yok) tek bir ateş uyarısı basar.
- [ ] **Step 5:** Commit: `detect.py: ateş etiketi (atış mantığı değişmedi)`

---

### Görev 3: Ölçüm hattı ve dağıtım

**Files:**
- Create: `src/ates_veri.py`
- Modify: `src/eval.py`, `src/dagit.py`, `README.md`
- Test: `tests/test_ates.py`

**Interfaces:**
- Produces: `ates_veri.test_hazirla(zip_yolu: Path, hedef: Path) -> int` (yazılan görüntü sayısı):
  zip'teki `test/images` → `hedef/test_seti/dfire_<kosul>_<no:05d>.jpg`, etiketi
  `hedef/etiketler/`, `classes.txt` = `duman`, `ates`. `<kosul>`: `yok`, `duman`, `ates`, `duman-ates`.
  `eval.py --hedef ates`.

Not: `veri_hazirla.py`'ye eklenmez; oradaki `onceki_temizle` `kaynak.csv`'de `,ates,` geçen
D-Fire satırlarını silerdi.

- [ ] **Step 1: Test** — iki test görüntülü (biri boş etiketli, biri `1 0.5 0.5 0.2 0.2`) ve bir
      train görüntülü küçük sahte zip:

```python
self.assertEqual(test_hazirla(zip_yolu, hedef), 2)   # train görüntüsü alınmaz
adlar = sorted(p.name.rsplit("_", 1)[0] for p in (hedef / "test_seti").iterdir())
self.assertEqual(adlar, ["dfire_ates", "dfire_yok"])
self.assertEqual((hedef / "etiketler" / "classes.txt").read_text().split(), ["duman", "ates"])
```

- [ ] **Step 2:** Çalıştır, FAIL gör.
- [ ] **Step 3:** `ates_veri.py` (varsayılan: `data/ham/dfire/D-Fire.zip` → `data/ates/`; görüntüler
      bayt olarak kopyalanır). `.gitignore`'a `data/ates/`.
      `eval.py --hedef ates`: model, boyut ve hedef `ATES_*`'tan gelir (`--model`, `--imgsz` ezer),
      gerçek kutular yalnız `ates`, özet sütunu `gercek_ates`, başlık satırına `hedef: ates`;
      `--canli` ile birlikte verilirse hata. `--hedef` yoksa çıktı bugünküyle aynı.
      `dagit.py`: `yolov10n_ates.pt` ve `.onnx` **varsa** pakete girer, yoksa hata vermez.
      README'ye ateş bölümü (çalıştırma, `--ates-yok`, veri hazırlama, ölçüm komutu).
- [ ] **Step 4:** Testler PASS; `.venv\Scripts\python.exe src\ates_veri.py` →
      `4306` görüntü yazıldığını bildirir.
- [ ] **Step 5:** Commit: `ateş modeli için test seti, eval --hedef ve dağıtım`

---

### Görev 4: Colab eğitim betiği

**Files:**
- Create: `src/egit_ates.py`, `notebooks/egitim_ates_colab.ipynb`
- Test: `tests/test_ates.py`

**Interfaces:**
- Produces: `egit_ates.listeleri_yaz(kok: Path, val_orani=0.1, tohum=0) -> Path`:
  `kok/train/images` dosyalarını tohumlu karıştırıp `train.txt` ve `val.txt` yazar, `data.yaml`
  yolunu döner. CLI: `--zip --taban --cikti [--epok 50] [--batch 32] [--devam]`.

- [ ] **Step 1: Test** — 20 boş dosyalı sahte klasör:

```python
yaml = listeleri_yaz(kok)
tr = (kok / "train.txt").read_text().split()
va = (kok / "val.txt").read_text().split()
self.assertEqual((len(tr), len(va)), (18, 2))
self.assertFalse(set(tr) & set(va))
self.assertIn("1: ates", yaml.read_text())
```

- [ ] **Step 2:** Çalıştır, FAIL gör.
- [ ] **Step 3:** Betik yalnız zip'in `train/` bölümünü açar; `imgsz=640`, `patience=15`,
      `project=<cikti>`, `name="ates"` (Drive'da: oturum kesilirse `--devam` ile `last.pt`'den).
      Bitince `best.pt` → `<cikti>/yolov10n_ates.pt`. `config.py`'ye bağımlı değil (Colab'a tek dosya gider).
      Not defteri: GPU kontrolü, Drive bağlama, `D-Fire.zip`'i yerele kopyalama,
      `pip install -q ultralytics==8.4.218`, betiği çalıştırma.
- [ ] **Step 4:** Testler PASS.
- [ ] **Step 5:** Commit: `Colab ateş modeli eğitimi`

---

### Görev 5: Eğitim (kullanıcı çalıştırır)

- [ ] Drive'da **Sürücüm** köküne yükle: `data/ham/dfire/D-Fire.zip` (3 GB),
      `models/yolov10n.pt`, `src/egit_ates.py`.
- [ ] Colab'da `notebooks/egitim_ates_colab.ipynb`, T4 GPU, hücreleri sırayla çalıştır.
- [ ] `yolov10n_ates.pt` → yerelde `models/`; eğitim klasörü → `runs/egitim/`.

---

### Görev 6: Ölçüm

**Files:** Modify: `docs/sonuclar.md`

- [ ] ```
      .venv\Scripts\python.exe src\eval.py --hedef ates --test-seti data/ates/test_seti --etiketler data/ates/etiketler --esikler 0.10,0.25,0.50 --ad ates
      ```
- [ ] C922 ile yanan karton: `.\calistir.cmd --kamera 1 --ham-kaydet`. Etiketlendi mi, hangi
      mesafede, `log.csv`'den güven ve FPS.
- [ ] Ölçülen değerleri `docs/sonuclar.md`'ye "Ateş modeli" bölümü olarak yaz; D-Fire
      train/test bağımsız olmama notunu ekle. Kutu çıkmadıysa bunu da yaz.
- [ ] Commit: `ateş modeli ölçüm sonuçları`
