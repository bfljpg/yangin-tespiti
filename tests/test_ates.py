# -*- coding: utf-8 -*-
"""
Ateş etiketleme testleri.

Çalıştırma (proje kökünden):
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import contextlib
import csv
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402
import detect  # noqa: E402
from dedektor import Dedektor  # noqa: E402


@unittest.skipUnless((config.MODEL_KLASORU / "yolov10n.pt").exists(), "models/yolov10n.pt yok")
class DedektorParametreleri(unittest.TestCase):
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


class SahteDedektor:
    """Model yüklemeden detect.main() döngüsünü denemek için. Ateş örneği hep tek 'ates'
    kutusu döner, canlı örneği hiçbir şey görmez."""
    ates_ornegi = None
    canli_ornegi = None
    ates_hatasi = None
    cikarim_hatasi = None

    def __init__(self, cihaz=None, min_guven=None, model_dosyasi=None, imgsz=None, hedefler=None):
        self.ates = hedefler == ["ates"]
        self.kare = None
        self.cihaz_aciklama, self.arka_uc = "CPU", "sahte"
        if self.ates:
            if SahteDedektor.ates_hatasi:
                raise SahteDedektor.ates_hatasi
            SahteDedektor.ates_ornegi = self
        else:
            SahteDedektor.canli_ornegi = self

    def infer(self, kare):
        self.kare = kare.copy()
        if not self.ates:
            return [], 1.0
        if SahteDedektor.cikarim_hatasi:
            raise SahteDedektor.cikarim_hatasi
        return [{"sinif": "ates", "sinif_id": 1, "guven": 0.9, "kutu": (500, 300, 600, 400)}], 2.0

    def isinma(self):
        pass

    def bilgi(self):
        return {"model_dosyasi": "sahte"}


class CanliTespitteAtes(unittest.TestCase):
    def kos(self, model_var=True, hata=None, ek=(), cikarim_hatasi=None):
        """detect.main()'i sentetik karelerle çalıştırır; (log satırları, olay satırları) döner."""
        SahteDedektor.ates_ornegi, SahteDedektor.ates_hatasi = None, hata
        SahteDedektor.cikarim_hatasi = cikarim_hatasi
        with tempfile.TemporaryDirectory() as gecici:
            gecici = Path(gecici)
            if model_var:
                (gecici / config.ATES_MODEL_DOSYASI).write_bytes(b"")
            argv = ["detect.py", "--test-mode", "--gosterme", "--max-kare", "8", *ek]
            with mock.patch.object(detect, "Dedektor", SahteDedektor):
                with mock.patch.multiple(config, MODEL_KLASORU=gecici, RUNS_KLASORU=gecici / "runs"):
                    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(detect.main(), 0)
            kosu = next((gecici / "runs").iterdir())
            with open(kosu / "log.csv", encoding="utf-8") as f:
                log = list(csv.DictReader(f))
            with open(kosu / "events.csv", encoding="utf-8") as f:
                olaylar = list(csv.DictReader(f))
        return log, olaylar

    def test_ates_loglanir_ama_atis_mantigina_girmez(self):
        log, olaylar = self.kos()
        self.assertEqual({s["sinif"] for s in log}, {"ates"})
        self.assertEqual({s["durum"] for s in log}, {"BEKLE"})
        self.assertIn("ates_cikarim_ms", log[0])
        self.assertEqual(olaylar, [])

    def test_ates_modeli_temiz_kare_gorur(self):
        self.kos()
        # Canlı modeli çizimden önce çalışır; ateş modeli de piksel piksel aynı kareyi görmeli
        self.assertTrue((SahteDedektor.ates_ornegi.kare == SahteDedektor.canli_ornegi.kare).all())

    def test_model_dosyasi_yoksa_canli_calisir(self):
        log, _ = self.kos(model_var=False)
        self.assertEqual(len(log), 8)
        self.assertEqual({s["sinif"] for s in log}, {""})

    def test_yanlis_model_programi_durdurmaz(self):
        log, _ = self.kos(hata=ValueError("sınıf yok"))
        self.assertEqual(len(log), 8)

    def test_cikarim_hatasi_canli_tespiti_durdurmaz(self):
        log, _ = self.kos(cikarim_hatasi=RuntimeError("DirectML hatası"))
        self.assertEqual(len(log), 8)
        self.assertEqual({s["ates_cikarim_ms"] for s in log}, {""})

    def test_ates_yok_bayragi(self):
        self.kos(ek=["--ates-yok"])
        self.assertIsNone(SahteDedektor.ates_ornegi)


class AtesTestSeti(unittest.TestCase):
    def test_yalniz_test_bolumu_kosul_adlariyla_yazilir(self):
        from ates_veri import test_hazirla
        with tempfile.TemporaryDirectory() as gecici:
            zip_yolu, hedef = Path(gecici) / "d.zip", Path(gecici) / "ates"
            with zipfile.ZipFile(zip_yolu, "w") as z:
                z.writestr("test/images/a.jpg", b"a")
                z.writestr("test/labels/a.txt", "")
                z.writestr("test/images/b.jpg", b"b")
                z.writestr("test/labels/b.txt", "1 0.5 0.5 0.2 0.2\n")
                z.writestr("train/images/c.jpg", b"c")
            self.assertEqual(test_hazirla(zip_yolu, hedef), 2)
            goruntuler = sorted((hedef / "test_seti").iterdir())
            self.assertEqual([p.name.rsplit("_", 1)[0] for p in goruntuler],
                             ["dfire_ates", "dfire_yok"])
            etiketler = hedef / "etiketler"
            self.assertEqual((etiketler / "classes.txt").read_text().split(), ["duman", "ates"])
            for g in goruntuler:      # her görüntünün etiketi aynı adla
                self.assertTrue((etiketler / f"{g.stem}.txt").exists())


class SabitAtesDedektoru:
    """Her görüntüde ortada tek 'ates' kutusu döner (eval.py'yi modelsiz denemek için)."""
    kurulum = None

    def __init__(self, **kw):
        SabitAtesDedektoru.kurulum = kw
        self.cihaz_aciklama, self.arka_uc = "CPU", "sahte"

    def infer(self, kare):
        return [{"sinif": "ates", "sinif_id": 1, "guven": 0.9, "kutu": (40, 40, 60, 60)}], 1.0

    def isinma(self):
        pass

    def bilgi(self):
        return {}


class AtesOlcumu(unittest.TestCase):
    def test_hedef_ates_dumani_saymaz_ve_ates_modelini_kullanir(self):
        import cv2
        import numpy as np
        import dedektor
        import eval as olcum
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            resimler, etiketler = kok / "resim", kok / "etiket"
            resimler.mkdir(), etiketler.mkdir()
            (etiketler / "classes.txt").write_text("duman\nates\n")
            jpg = cv2.imencode(".jpg", np.zeros((100, 100, 3), dtype=np.uint8))[1].tobytes()
            for ad, satirlar in (("dfire_duman-ates_0", "0 0.2 0.2 0.1 0.1\n1 0.5 0.5 0.2 0.2\n"),
                                 ("dfire_duman_1", "0 0.5 0.5 0.2 0.2\n")):
                (resimler / f"{ad}.jpg").write_bytes(jpg)
                (etiketler / f"{ad}.txt").write_text(satirlar)
            argv = ["eval.py", "--hedef", "ates", "--test-seti", str(resimler),
                    "--etiketler", str(etiketler)]
            degisen = {a: getattr(config, a) for a in ("TEST_SETI_KLASORU", "ETIKET_KLASORU",
                                                       "GORUNTU_BOYUTU", "SINIF_SIKI_ESLESME")}
            degisen["RUNS_KLASORU"] = kok / "runs"
            with mock.patch.multiple(config, **degisen), mock.patch.object(sys, "argv", argv):
                with mock.patch.object(dedektor, "Dedektor", SabitAtesDedektoru):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(olcum.main(), 0)
            kosu = next((kok / "runs").iterdir())
            with open(kosu / "ozet.csv", encoding="utf-8") as f:
                toplam = [s for s in csv.DictReader(f) if s["kosul"] == "TOPLAM"][0]
        self.assertEqual(toplam["gercek_ates"], "1")            # duman kutuları sayılmaz
        self.assertEqual(toplam["dogru_tespit"], "1")
        self.assertEqual(toplam["alarmli_bos_goruntu"], "1")    # yalnız dumanlı görüntüde ateş alarmı
        self.assertEqual(SabitAtesDedektoru.kurulum["model_dosyasi"], config.ATES_MODEL_DOSYASI)
        self.assertEqual(SabitAtesDedektoru.kurulum["hedefler"], ["ates"])
        self.assertEqual(SabitAtesDedektoru.kurulum["imgsz"], config.ATES_GORUNTU_BOYUTU)


class EgitimListeleri(unittest.TestCase):
    def test_train_val_ayrik_ve_sinif_adlari_dogru(self):
        from egit_ates import listeleri_yaz
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            (kok / "train" / "images").mkdir(parents=True)
            for i in range(20):
                (kok / "train" / "images" / f"{i}.jpg").write_bytes(b"")
            yaml = listeleri_yaz(kok)
            tr = (kok / "train.txt").read_text().split()
            va = (kok / "val.txt").read_text().split()
            self.assertEqual((len(tr), len(va)), (18, 2))
            self.assertFalse(set(tr) & set(va))
            self.assertIn("0: duman", yaml.read_text())
            self.assertIn("1: ates", yaml.read_text())


if __name__ == "__main__":
    unittest.main()
