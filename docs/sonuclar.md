# Test sonuçları: hazır model, v2, v3, v4

Tüm sayılar bu bilgisayarda `src/eval.py` ile gerçekten çalıştırılıp ölçüldü
(tarih: 2026-11-28 ve 2026-11-29). Val sonuçları buraya alınmadı; rapora girecek tek
kaynak bu test ölçümüdür. Bunlar **açık veri setlerinde değerlendirme**dir; C922 ile yerde
doğrulama yerine geçmez.

## Test seti (eğitimde hiç kullanılmadı)

1961 görüntü, 2884 gerçek canlı kutusu: ExDark 500, RTTS 500, ForestPersons 500,
D-Fire 461 (canlı yok, yanlış alarm ölçer). Ayrıntı: `docs/veri_setleri.md`.
Ölçüt: IoU 0,5, güvene göre sıralı açgözlü eşleştirme. "Doğru tespit oranı" = TP / gerçek canlı
(recall), "kesinlik" = TP / tüm tahminler. Karşılaştırma için tüm sınıflar tek "canlı" sayıldı
(`--canli`), böylece 7 sınıflı ve tek sınıflı modeller aynı kuralla ölçüldü.

## Modeller

| Ad | Mimari | Sınıf | Giriş | Not |
|---|---|---|---|---|
| Hazır | yolov10n (COCO) | 80, 7'si hedef | 640 | ince ayar yok |
| v2 | yolov10n | 7 sınıf | 640 | AdamW lr0 2e-4, ilk 10 katman donuk, 50 epok |
| v3 | yolov10s | tek (canli) | 960 | AdamW lr0 1,5e-4, 40 epok, en iyi epok 30 |
| v4 | yolov10s | tek (canli) | 960 | v3 ile aynı ayarlar, tek fark: D-Fire'dan 434 negatif eklendi |

Eğitim ayarları Colab oturumunun kayıtlarına (Drive `yangin_runs/`, `egitim_v4.py`) dayanıyor;
v1 hatalı çıktığı için kullanılmadı. Eğitim verisi: COCO, ExDark, RTTS, ForestPersons
(train 6885, val 1215). v4'te buna D-Fire train bölümünden 434 negatif eklendi
(370 train, 64 val); modellerin bir şey bulduğu 66 görüntü baştan dışlandı, kalanlar elle
kontrol edilmedi. v3 kesintiye uğradığı için `resume` ile sürdürüldü; v4 ise kesintisiz tek
koşuda 40 epok eğitildi, en iyi epok 29 (v3 ile bit düzeyinde aynı gidişat beklenmemeli).

## Genel sonuç (CPU, tüm test seti)

Doğru tespit oranı / kesinlik. "D-Fire alarm" = 461 canlısız görüntüden en az bir tespit çıkanlar.

| Eşik | Model | Doğru tespit oranı | Kesinlik | Yanlış alarm | D-Fire alarm |
|---|---|---|---|---|---|
| 0,25 | Hazır | 0,565 | 0,886 | 209 | 6 |
| 0,25 | v2 | 0,766 | 0,811 | 514 | 24 |
| 0,25 | v3 (960) | 0,820 | 0,847 | 426 | 28 |
| 0,25 | v4 (960) | 0,819 | 0,841 | 445 | 13 |
| 0,10 | Hazır | 0,646 | 0,740 | 656 | 22 |
| 0,10 | v2 | 0,815 | 0,661 | 1204 | 69 |
| 0,10 | v3 (960) | 0,856 | 0,741 | 864 | 73 |
| 0,10 | v4 (960) | 0,853 | 0,743 | 852 | 24 |
| 0,50 | Hazır | 0,437 | 0,957 | 57 | 1 |
| 0,50 | v2 | 0,684 | 0,920 | 171 | 6 |
| 0,50 | v3 (960) | 0,764 | 0,914 | 207 | 8 |
| 0,50 | v4 (960) | 0,763 | 0,922 | 186 | 6 |

Hazır modelin 7 sınıflı sıkı eşleşmeyle eşik 0,5 sonucu: doğru tespit oranı 0,432, kesinlik 0,946,
71 yanlış alarm, D-Fire'da 1 alarm.

## Kaynağa göre (eşik 0,25; doğru tespit oranı / kesinlik)

| Kaynak | Hazır | v2 | v3 | v4 |
|---|---|---|---|---|
| ExDark (gece) | 0,615 / 0,840 | 0,678 / 0,799 | 0,712 / 0,831 | 0,706 / 0,822 |
| RTTS (pus) | 0,633 / 0,897 | 0,752 / 0,827 | 0,824 / 0,829 | 0,809 / 0,835 |
| ForestPersons (orman) | 0,450 / 0,921 | 0,839 / 0,822 | 0,884 / 0,908 | 0,902 / 0,873 |

ForestPersons, görünürlüğe göre doğru tespit oranı (eşik 0,25):

| Görünürlük | Hazır | v2 | v3 | v4 |
|---|---|---|---|---|
| %20 | 0,171 | 0,612 | 0,653 | 0,724 |
| %40 | 0,269 | 0,786 | 0,850 | 0,863 |
| %70 | 0,480 | 0,874 | 0,923 | 0,947 |
| %100 | 0,680 | 0,958 | 0,989 | 0,981 |

v3 → v4, D-Fire alt koşulları (eşik 0,25, alarmlı görüntü): ateş ve duman yok 15/244 → 6/244,
yalnız duman 12/115 → 5/115, yalnız ateş 0/26 → 0/26, ikisi birden 1/76 → 2/76.

## Çıkarım süresi (bu bilgisayar, görüntü başına ortalama, ön/son işlem dahil, kamera dahil değil)

| Model | CPU | DirectML (AMD) |
|---|---|---|
| Hazır | 11,8 ms | 14,0 ms |
| v2 (640) | 11,6 ms | 13,0 ms |
| v3 (960) | 42,3 ms | 26,7 ms |
| v3 (640 giriş) | 21,8 ms | 18,1 ms |
| v4 (960) | 41,8 ms | 27,7 ms |
| v4 (640 giriş) | 21,3 ms | 17,9 ms |

## Yorum

- İnce ayar, zor koşullarda hazır modele göre büyük fark yaratıyor (özellikle orman ve pus).
- v4, D-Fire (ateş/duman, canlı yok) sahnelerindeki yanlış alarmı yaklaşık yarıya indirdi
  (0,25 eşikte 28 → 13, 0,10 eşikte 73 → 24) ve doğru tespit oranını değiştirmedi.
- **Toplam yanlış alarm v4'te azalmadı** (0,25 eşikte 426 → 445): kazanç ateş/duman sahnelerine
  özgü; ForestPersons'ta kesinlik 0,908 → 0,873 düştü.
- Her model tek tohumla bir kez eğitildi; yaklaşık 1 puanlık farklar eğitim gürültüsü olabilir.
- v3 ve v4, 960 girişte 640'a göre daha yüksek doğru tespit oranı veriyor (0,25 eşikte 0,820 / 0,819
  ve 0,797 / 0,796); D-Fire'da 0,10 ve 0,25 eşiklerinde alarmlı görüntü de daha az. 0,50 eşikte bu
  tutmuyor (v3: 960'ta 8, 640'ta 4; v4: 6 ve 7; sayılar küçük). 960 yaklaşık 2 kat yavaş.
  CPU'da 960 (~42 ms) 30 FPS kamerayı yakalamaz; DirectML'de (~27 ms) sınırda.
  Gerçek zamanlı davranış C922 ile ayrıca ölçülmeli.

## Sınırlar

- D-Fire'ın train ve test bölümleri bağımsız değil (test görüntülerine çok benzeyen 153 aday
  atıldı, `src/dfire_negatif.py`). D-Fire sonucu bu yüzden biraz iyimser olabilir.
- v4'ün 434 negatifi elle kontrol edilmedi; içinde modellerin görmediği küçük/uzak bir canlı
  olabilir. Test setinde doğru tespit oranı düşmedi, ama test setinde küçük/uzak canlı ve hayvan
  azdır; bu, riskin olmadığını göstermez, yalnızca belirgin bir kayıp görünmediği anlamına gelir.
- RTTS'te eğitim ve test sahneleri aynı trafik kameralarından olabilir (sahne ayrımı
  doğrulanmadı). ForestPersons'ta train/val/test farklı video klasörlerinden (kontrol edildi).
- Test setinde hayvan örneği az: horse/cow/sheep/bird sınıflarında unutma ölçülmedi.
- Görüntüler RGB; termal veri yok. Uçuş ve saha testi yok. Bu belgede eşik seçimi yapılmadı:
  0,10, 0,25 ve 0,50 için sonuçlar yan yana verildi. Çalışma noktası C922 ile saha ölçümüne göre
  belirlenmelidir.
- Her model tek koşu ve tek tohumla ölçüldü; bu belgede güven aralığı yok.
- 0,85 recall / 0,80 kesinlik hedefi (çalışma sırasında konmuş, proje belgesinde yazılı değil)
  test setinde de aynı anda sağlanamadı: v3/v4 0,10 eşikte recall ~0,855, kesinlik ~0,74.

## Çıktılar (yerelde, git'te yok: `runs/`)

`runs/eval_20261128_195053_hazir_canli_cpu`, `…195157_v2_canli_cpu`, `…195229_v3_960_cpu`,
`runs/eval_20261129_082334_v4_960_cpu`; DirectML ve 640 koşuları aynı adlandırmayla.
Her klasörde `ozet.txt`, `ozet.csv`, `goruntu_sonuclari.csv`, `ayarlar.json`.

Yeniden üretme (örnek, v4):

```powershell
python src/eval.py --test-seti data/acik/test_seti --etiketler data/acik/etiketler --esikler 0.10,0.25,0.50 --canli --imgsz 960 --model yolov10s_canli_960_v4.pt --cihaz cpu --ad v4_960_cpu
```
