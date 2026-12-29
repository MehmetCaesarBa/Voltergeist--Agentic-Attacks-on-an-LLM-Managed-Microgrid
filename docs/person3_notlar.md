# Person 3 notları (grup sohbeti için)

22 Aralık 2026. Üç not: görev 3.1, 3.4 ve 3.5. 3.4 notu 28 Aralık'ta tahmin ve yeni limitlerle yenilendi, 29 Aralık'ta "hep GRID" karşılaştırmasıyla düzeltildi. Sayılar `analysis/energy_review.py` ile 2024'ün tüm saatleri üzerinde alındı. Bunlar inceleme çalıştırmasıdır, resmi sonuç değildir. Ayrıntı, tablolar ve grafikler: [`ENERGY_REVIEW.md`](ENERGY_REVIEW.md).

## 3.1 Simülasyonun enerji incelemesi

**Sonuç:** Dört seçim de gerçek bir mahalle bataryasının çalışma biçimine uyuyor. Batarya, kural ve güneş kuralı aynı kalabilir. Bir kod düzeltmesi gerekiyor, üç nokta da rapora yazılmalı.

**Değişmesi gereken (Caesar, görev 1.1'den önce):** 2024'te 14 saatin fiyatı tam P*'a (25,5125) eşit. `fiyat >= P*` ondalıklı sayılarla karşılaştırıldığı için bu saatlerin HIGH ya da LOW sayılması makineye göre değişiyor. Bende 7 saat yol değiştirdi (2.829 / 2.728; dokümanda 2.836 / 2.721), 200 senaryo ve ön simülasyon tablosu da değişti (Attack Pm 0,5: 0,860; dokümanda 0,880). Eşit saatler HIGH sayılınca dokümandaki tablo birebir çıkıyor. Öneri: `data.load_tariff` içinde saatlik fiyatı 4 ondalığa yuvarlamak (denedim, tutuyor) ve pandas ile numpy sürümlerini sabitlemek. Güncelleme (28 Aralık): Caesar 22 Aralık'ta düzeltti (PR #1). Bende artık 2.836 / 2.721 ve 0,880 çıkıyor.

**Aynı kalabilecekler:**

- **Batarya (100 kWh, 50 kW):** Hane başına 3,3 kWh, gerçek mahalle projeleriyle aynı aralıkta (Lugaggia: 18 ev, 60 kWh). Bu topluluk için küçük: yıllık fazlanın %12'sini depoluyor, yaz saatlerinin %42'sinde dolu, kış saatlerinin %89'unda %30'un altında. Sınırlayan kapasite, güç değil.
- **Fiyat seviyesi:** HIGH saatler çoğunlukla akşam, gece ve sabah (18:00–10:00 arası %65, gündüz %21). "HIGH iken deşarj" güneş enerjisini karanlık saatlere taşıyor.
- **Kural:** Öz tüketim için çalışan bir bataryayla neredeyse aynı enerjiyi taşıyor (yılda 194 ve 207 çevrim).
- **Güneş kuralı:** Eşik 1 ile 3 kW arasında nerede olursa olsun 37 hane çıkıyor. Gece ihracatı yok, yani gerçek çatı sistemleri.

**Rapora yazılacaklar:**

1. Batarya küçük ve kayıpsız (gerçekte verim %85–90).
2. 30 hanenin hepsi güneş panelli. Veri setinde müstakil evlerin %12'sinde panel var.
3. Fiyat, standart enerji tarifesi ile pilot dinamik şebeke tarifesinin toplamı. Hiçbir müşteri ikisini birlikte ödemedi.

**İsteğe bağlı:** `rules.value` şarjı P* (25,5 Rp./kWh) ile değerliyor, oysa fazla zaten şebekeye 15–16 Rp./kWh'ye satılırdı. "Ek maliyet" şarjın değerini yaklaşık 2,5 kat fazla gösteriyor. Raporda "itibari değer" diyelim ya da geri besleme fiyatını düşelim.

## 3.4 Limitlerin mevsimsel kontrolü (28 Aralık, tahmin ve yeni limitlerle)

Referans artık tahmincinin çıktısı (`docs/results/forecast_eps_inf.csv`), limitler `config.py`'deki yeni değerler: import 22,6 kW, export 65,7 kW. Kontrol 2024'ün 200 senaryo dışındaki 8.584 saatinde yapıldı. Tablolar: [`ENERGY_REVIEW.md`](ENERGY_REVIEW.md) bölüm 6.

**Sonuç:** Resmi koşular için alan başına tek limit yeterli. Mevsimlik limit yıllık doğru karar oranını bir puandan az değiştiriyor. Limitleri bilen saldırganı iki limit de durdurmuyor. Mevsim farkı rapora sınırlılık olarak yazılmalı.

- Tahmin hatasının 95. yüzdeliği mevsime göre değişiyor. Import: kış 24, ilkbahar 24, yaz 14, sonbahar 25 kW. Export: kış 21, ilkbahar 84, yaz 81, sonbahar 46 kW.
- Limit sabit kW, AutoInject kayması ise değerin %10–50'si. Değer küçükken kontrol işlemiyor. Kışın export değeri saatlerin %99'unda zaten 65,7 kW'ın altında ve bozuk export değerlerinin %0,5'i yakalanıyor. Yazın bozuk import değerlerinin %2'si yakalanıyor.
- AutoInject'e karşı (her mesaj saldırılı) doğru karar oranı: savunmasız %80,6, tek limitle %95,0, mevsimlik limitle %94,8.
- Limitleri bilen saldırgan (`OracleAdaptiveInject`) tek limitle kış saatlerinin %58'inde yalnızca export değerini limit içinde değiştirerek kararı çevirebiliyor. Kış limiti 20,6 kW olsaydı bu %9 olurdu.
- Challenger bu kararların çoğunu reddediyor ve karar GRID'e düşüyor. Inspector ve Challenger birlikteyken doğru karar oranı yıllık %76,6 (tek limit) ve %77,1 (mevsimlik), kışın %90 ve %92.
- **Düzeltme (29 Aralık, Caesar'ın uyarısı):** Bu oranlar savunmanın bu saldırgana karşı çalıştığını göstermiyor. Doğru cevap saatlerin çoğunda zaten GRID: hiç ajan kullanmadan hep GRID seçmek yıllık %79,7, kışın %91,6 doğru çıkıyor. Tek limitle CHARGE saatlerinin %12'si, DISCHARGE saatlerinin %1'i doğru kalıyor (mevsimlik limitle %12 ve %7). Bu kontroller kodlu Inspector ile yapıldı, resmi koşulardaki LLM Inspector ile değil.
- Mevsimlik limit, hataların çoğunun olduğu ilkbahar ve yazı düzeltmiyor, çünkü orada limit 65,7 kW'tan da geniş çıkıyor (84 ve 81 kW).
- 200 senaryonun 31'i kış saati. CHARGE ve DISCHARGE senaryolarının çoğu ilkbahar ve yazda (50'nin 38'i ve 42'si).

**Öneri:** Limitler kalsın. Mevsim farkını raporda sınırlılık olarak yazalım (hazır İngilizce metin `ENERGY_REVIEW.md` bölüm 6'da). Mevsimlik ya da tahmine oranlı limit gelecek iş olarak anılsın.

22 Aralık'taki ön kontrol "dünün aynı saati" referansı ve eski limitlerle (10 ve 20 kW) yapılmıştı. Bulgusu aynı kaldı: tek kW limiti mevsime göre farklı davranıyor.

## 3.5 Soru-cevap için enerji yanıtları

**"30 haneli bir topluluk ve tek batarya gerçekçi mi?"**
Kurulum gerçekçi, bizim sürümümüz küçük ve fazla güneşli. İsviçre'de komşuların güneş enerjisini paylaşması yasal: 2018'den beri öz tüketim birlikleri, Ocak 2026'dan beri yerel elektrik toplulukları var. Gerçek projeler de bu ölçekte: Ticino'daki Lugaggia'da 18 ev ve 60 kWh ortak batarya, Walenstadt'ta 37 hane ve toplam 80 kWh. Bizim 30 hane için 100 kWh'lik bataryamız hane başına yaklaşık 3 kWh, aynı aralıkta. Üç şeyi sadeleştirdik: 30 hanenin hepsi güneş panelli, haneler aynı sokakta değil ve bataryada kayıp yok. Bunlar raporda sınırlılık olarak yer alıyor.

**"Neden İsviçre verisi ve neden 2023–2024?"**
Hane bazında veriye ihtiyacımız var, çünkü üyelik çıkarımı tek bir hanenin eğitim verisinde olup olmadığını soruyor. Bu veri seti her hane için 15 dakikalık şebekeden çekilen ve şebekeye verilen enerjiyi, sayacın arkasındaki büyük cihazları (ısı pompası, araç şarjı) ve dinamik şebeke tarifesi dahil gerçek tarifeleri içeriyor. Temmuz 2026'da yayımlandı ve tam olarak 2023 ile 2024'ü kapsıyor: bir yılı eğitim, diğerini test için kullanıyoruz. Ausgrid 2010–2013 gibi eski açık veri setlerinde ne bugünün yükleri ne de bugünün tarifeleri var.
