# Ateş etiketleme – kısa tasarım (2026-12-08)

Durum: onay bekliyor.

## Amaç

Demoda yanan karton gösterildi, sistem hiçbir şey etiketlemedi: v4 modelinin tek sınıfı
`canli`. İstenen: ateş görününce ekranda ateş diye etiketlensin.

## Hedefler

- Kamerada alev görününce kırmızı kutu ve `ates <güven>` yazısı.
- Ateş tespitleri `runs/<zaman>/log.csv` içine kaydedilir.
- Ateş modelinin başarısı ölçülür; rapora yalnız ölçülen sayı girer.

## Kapsam dışı

- **Atış mantığı değişmez.** HAZIR/ATIŞ yalnız `canli` tespitine bakar; ateş tespiti
  karar mantığına hiç verilmez, `events.csv` aynı kalır.
- Duman etiketi gösterilmez.
- v4 canlı modeli yeniden eğitilmez; `docs/sonuclar.md` sayıları geçerli kalır.

## Yaklaşımlar

| Yol | Artı | Eksi |
|---|---|---|
| **Ayrı ateş modeli** (yolov10n, D-Fire, 640) — seçilen | Ölçülebilir; canlı modeline dokunmaz | Colab eğitimi gerekir; kare başına ek çıkarım |
| Renk/titreşim kuralı | Eğitimsiz, hemen | Turuncu nesne ve lambada yanlış alarm; rapor için zayıf |
| Tek birleşik model (canli + ates) | Tek çıkarım | D-Fire'da canlı etiketi yok; v4 ölçümleri boşa gider |

## Tasarım

**Veri.** `data/ham/dfire/D-Fire.zip`: `train/images` 17221, `test/images` 4306 (arşivden
sayıldı). Eğitim ve doğrulama yalnız `train`'den, ölçüm yalnız `test`'ten. İki sınıf da
eğitilir (0 = duman, 1 = ates), ekranda yalnız `ates` gösterilir.

**Eğitim.** Colab (T4). Bu bilgisayarda NVIDIA eğitimi yok. Çıktı `models/yolov10n_ates.pt`.

**Kod.**
- `config.py`: `ATES_MODEL_DOSYASI`, `ATES_GORUNTU_BOYUTU = 640`, `ATES_GUVEN_ESIGI = 0.25`.
- `dedektor.py`: giriş boyutu ve hedef sınıf parametre olur; varsayılan davranış değişmez.
- `detect.py`: ikinci dedektör; `--ates-yok` ile kapanır. Ateş modeli dosyası yoksa uyarır
  ve eskisi gibi yalnız canlı tespitiyle çalışır.
- `log.csv`: ateş tespitleri `sinif=ates` satırı olur, sona `ates_cikarim_ms` sütunu eklenir.
  `cikarim_ms` yalnız canlı modelidir (eski koşularla karşılaştırılabilir kalsın).
- `eval.py`: hedef sınıf seçeneği, D-Fire test bölümünde `ates` ölçümü.
- `dagit.py`: ateş modeli de pakete girer.

**Yazı.** OpenCV'nin yazı tipi `ş` çizemez; ekranda `ates` yazar.

## Ölçüm

1. D-Fire test: doğru tespit oranı, kesinlik, ateşsiz görüntülerde alarm oranı
   (eşik 0,10 / 0,25 / 0,50).
2. C922 ile yanan karton: `--ham-kaydet` ile kayıt; etiketlenip etiketlenmediği gözlem
   olarak yazılır.
3. İki model birlikte çalışırken FPS.

Başarı için önceden bir sayı konmadı.

## Riskler

- D-Fire train ve test bölümleri tam bağımsız değil (`docs/sonuclar.md`); test sonucu
  iyimser olabilir.
- Küçük karton alevi D-Fire sahnelerinden farklı olabilir; model onu kaçırabilir. Bu ancak
  eğitimden sonra kamerayla görülür.
- İkinci model FPS'i düşürür; 5 ardışık kare daha uzun sürer, HAZIR'a geçiş gecikir.
  Ne kadar olduğu ölçülecek.

## Uygulayana bırakılan

Veri hazırlama komutunun ve Colab not defterinin biçimi, eğitim ayarları (epok, batch).
