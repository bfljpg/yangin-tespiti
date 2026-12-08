# -*- coding: utf-8 -*-
"""
Ateş etiketleme testleri.

Çalıştırma (proje kökünden):
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
