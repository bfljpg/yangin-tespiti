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
    ates_hatasi = None

    def __init__(self, cihaz=None, min_guven=None, model_dosyasi=None, imgsz=None, hedefler=None):
        self.ates = hedefler == ["ates"]
        self.kare = None
        self.cihaz_aciklama, self.arka_uc = "CPU", "sahte"
        if self.ates:
            if SahteDedektor.ates_hatasi:
                raise SahteDedektor.ates_hatasi
            SahteDedektor.ates_ornegi = self

    def infer(self, kare):
        if not self.ates:
            return [], 1.0
        self.kare = kare.copy()
        return [{"sinif": "ates", "sinif_id": 1, "guven": 0.9, "kutu": (500, 300, 600, 400)}], 2.0

    def isinma(self):
        pass

    def bilgi(self):
        return {"model_dosyasi": "sahte"}


class CanliTespitteAtes(unittest.TestCase):
    def kos(self, model_var=True, hata=None, ek=()):
        """detect.main()'i sentetik karelerle çalıştırır; (log satırları, olay satırları) döner."""
        SahteDedektor.ates_ornegi, SahteDedektor.ates_hatasi = None, hata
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
        self.assertTrue(SahteDedektor.ates_ornegi.kare[:75, :430].any())   # bilgi paneli çizilmemiş

    def test_model_dosyasi_yoksa_canli_calisir(self):
        log, _ = self.kos(model_var=False)
        self.assertEqual(len(log), 8)
        self.assertEqual({s["sinif"] for s in log}, {""})

    def test_yanlis_model_programi_durdurmaz(self):
        log, _ = self.kos(hata=ValueError("sınıf yok"))
        self.assertEqual(len(log), 8)

    def test_ates_yok_bayragi(self):
        self.kos(ek=["--ates-yok"])
        self.assertIsNone(SahteDedektor.ates_ornegi)


if __name__ == "__main__":
    unittest.main()
