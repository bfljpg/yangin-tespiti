\# Proje bağlamı

TÜBİTAK 2209-A projesi: orman yangınında mahsur kalan canlıların otomatik tespiti ve

yangın topu bırakma modülü. İHA yok, termal kamera yok. Prototip Logitech C922 Pro

(RGB webcam) ile yerde doğrulanıyor. Sonuç raporu için GERÇEK ölçüm üretmek amaç.



\# Kurallar

\- Sadece gerçekten çalıştırılıp ölçülen sonuçlar raporlanır. Uydurma sayı yok.

\- Her koşuda çıktılar runs/ altına zaman damgalı CSV olarak kaydedilir

&#x20; (kare no, zaman, sınıf, güven skoru, çıkarım süresi ms, FPS).

\- Karar mantığı: hedef sınıf belirli güven eşiğini belirli ardışık kare sayısında

&#x20; aşarsa HAZIR, operatör onayıyla ATIŞ. Eşik ve kare sayısı parametre olsun.

\- Windows, AMD veya NVIDIA ve CPU yedeği; ağır bağımlılık ekleme.

\- Kod sade ve Türkçe yorumlu olsun; her script tek komutla çalışsın.



\# Çıktılar

src/detect.py (canlı tespit + log), src/eval.py (test setinden başarı oranı),

README.md (nasıl çalıştırılır).

