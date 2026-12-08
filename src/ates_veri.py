# -*- coding: utf-8 -*-
"""
Ateş modeli için test seti: D-Fire arşivinin YALNIZ test bölümünü eval.py'nin beklediği
düzene açar. Eğitim bu bölümü hiç görmez (egit_ates.py yalnız train bölümünü kullanır).

Kullanım (proje kökünden):
    python src/ates_veri.py

Girdi : data/ham/dfire/D-Fire.zip
Çıktı : data/ates/test_seti/dfire_<kosul>_<no>.jpg   data/ates/etiketler/<aynı_ad>.txt
        data/ates/etiketler/classes.txt (0 = duman, 1 = ates)
        kosul: yok, duman, ates, duman-ates

veri_hazirla.py'ye bilerek eklenmedi: oradaki temizlik adımı kaynak.csv'de ",ates," geçen
D-Fire satırlarını silerdi.
"""
import sys
import zipfile
from pathlib import Path

import config
from veri_hazirla import DFIRE_SINIF

ZIP = config.KOK / "data" / "ham" / "dfire" / "D-Fire.zip"
HEDEF = config.KOK / "data" / "ates"


def test_hazirla(zip_yolu: Path, hedef: Path) -> int:
    """Zip'teki test/images ve etiketlerini hedefe yazar; yazılan görüntü sayısını döner."""
    resim_klasoru, etiket_klasoru = hedef / "test_seti", hedef / "etiketler"
    for k in (resim_klasoru, etiket_klasoru):
        k.mkdir(parents=True, exist_ok=True)
        for eski in k.glob("dfire_*"):
            eski.unlink()
    adlar = [DFIRE_SINIF[i] for i in sorted(DFIRE_SINIF)]
    (etiket_klasoru / "classes.txt").write_text("\n".join(adlar) + "\n", encoding="utf-8")

    with zipfile.ZipFile(zip_yolu) as z:
        tum = set(z.namelist())
        resimler = sorted(a for a in tum if a.startswith("test/images/")
                          and Path(a).suffix.lower() in config.GORUNTU_UZANTILARI)
        for no, resim in enumerate(resimler):
            etiket = f"test/labels/{Path(resim).stem}.txt"
            metin = z.read(etiket).decode("utf-8") if etiket in tum else ""
            siniflar = {int(float(s.split()[0])) for s in metin.splitlines() if s.strip()}
            kosul = "-".join(DFIRE_SINIF[c] for c in sorted(siniflar) if c in DFIRE_SINIF) or "yok"
            ad = f"dfire_{kosul}_{no:05d}"
            # Görüntü yeniden kodlanmaz, arşivdeki baytlar aynen yazılır
            (resim_klasoru / f"{ad}{Path(resim).suffix.lower()}").write_bytes(z.read(resim))
            (etiket_klasoru / f"{ad}.txt").write_text(metin, encoding="utf-8")
    return len(resimler)


def main():
    if not ZIP.exists():
        print(f"[HATA] D-Fire arşivi yok: {ZIP} (README: D-Fire'ı elle indirin).")
        return 1
    n = test_hazirla(ZIP, HEDEF)
    print(f"[TAMAM] {n} görüntü yazıldı: {HEDEF}")
    print("Ölçüm: python src/eval.py --hedef ates --test-seti data/ates/test_seti "
          "--etiketler data/ates/etiketler --esikler 0.10,0.25,0.50 --ad ates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
