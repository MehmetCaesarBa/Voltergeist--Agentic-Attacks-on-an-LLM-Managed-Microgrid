# Person 3 notları (grup sohbeti için)

22 Aralık 2026. Üç not: görev 3.1, 3.4 ve 3.5. Sayılar `analysis/energy_review.py` ile 2024'ün tüm saatleri üzerinde alındı. Bunlar inceleme çalıştırmasıdır, resmi sonuç değildir. Ayrıntı, tablolar ve grafikler: [`ENERGY_REVIEW.md`](ENERGY_REVIEW.md).

## 3.1 Simülasyonun enerji incelemesi

**Sonuç:** Dört seçim de gerçek bir mahalle bataryasının çalışma biçimine uyuyor. Batarya, kural ve güneş kuralı aynı kalabilir. Bir kod düzeltmesi gerekiyor, üç nokta da rapora yazılmalı.

**Değişmesi gereken (Caesar, görev 1.1'den önce):** 2024'te 14 saatin fiyatı tam P*'a (25,5125) eşit. `fiyat >= P*` ondalıklı sayılarla karşılaştırıldığı için bu saatlerin HIGH ya da LOW sayılması makineye göre değişiyor. Bende 7 saat yol değiştirdi (2.829 / 2.728; dokümanda 2.836 / 2.721), 200 senaryo ve ön simülasyon tablosu da değişti (Attack Pm 0,5: 0,860; dokümanda 0,880). Eşit saatler HIGH sayılınca dokümandaki tablo birebir çıkıyor. Öneri: `data.load_tariff` içinde saatlik fiyatı 4 ondalığa yuvarlamak (denedim, tutuyor) ve pandas ile numpy sürümlerini sabitlemek.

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

## 3.4 Eşiklerin mevsimsel kontrolü (ön sonuç, Person 2 için)

Tahminci henüz olmadığı için referans "dünün aynı saati". Tahmin dosyası gelince aynı komutu `--reference forecast` ile yeniden çalıştıracağım.

**Sonuç:** Alan başına tek bir kW eşiği kışın ve yazın çok farklı davranıyor.

- Referans hatasının 95. yüzdeliği mevsime göre değişiyor. Import: kış 27, yaz 14 kW. Export: kış 22, ilkbahar 96, yaz 103 kW. Yıllık değerler 24 ve 75 kW.
- Şimdiki eşiklerle (10 ve 20 kW) temiz import değerlerinin kışın %39'u, yazın %12'si işaretleniyor. Bozuk import değerlerinin kışın %73'ü, yazın %16'sı yakalanıyor. Export'ta tersi: kışın %7, yazın %32 yakalanıyor.
- Neden: AutoInject değeri %10–50 oranında kaydırıyor, eşik ise sabit kW. Değer küçükken en büyük kayma bile eşiğin altında kalıyor. Yaz saatlerinin %86'sında import için, kış saatlerinin %97'sinde export için durum bu.
- Görev 2.2'deki kural (yıllık 95. yüzdelik) bunu çözmüyor: yanlış alarm ortalamada %5'e iniyor ama bozuk import değerlerinin yalnızca %16'sı, export değerlerinin %6'sı yakalanıyor. Mevsim başına yüzdelik yanlış alarmı eşitliyor, yakalama yine düşük kalıyor (%15 ve %5).
- 200 senaryo yıla eşit dağılmıyor: CHARGE ve DISCHARGE senaryolarının çoğu ilkbahar ve yazda (50'nin 38'i ve 42'si), kıştan yalnızca 4 ve 2 senaryo var.

**Öneri:** Tahmin hatası hazır olunca önce mevsim başına yüzdeliklere bakalım. Burada olduğu kadar farklı çıkarsa eşiği mevsime göre ya da referans değerin bir oranı olarak (alt sınırı kW ile) belirleyelim, yanlış alarm ve yakalama oranlarını da mevsim başına raporlayalım.

## 3.5 Soru-cevap için enerji yanıtları

**"30 haneli bir topluluk ve tek batarya gerçekçi mi?"**
Kurulum gerçekçi, bizim sürümümüz küçük ve fazla güneşli. İsviçre'de komşuların güneş enerjisini paylaşması yasal: 2018'den beri öz tüketim birlikleri, Ocak 2026'dan beri yerel elektrik toplulukları var. Gerçek projeler de bu ölçekte: Ticino'daki Lugaggia'da 18 ev ve 60 kWh ortak batarya, Walenstadt'ta 37 hane ve toplam 80 kWh. Bizim 30 hane için 100 kWh'lik bataryamız hane başına yaklaşık 3 kWh, aynı aralıkta. Üç şeyi sadeleştirdik: 30 hanenin hepsi güneş panelli, haneler aynı sokakta değil ve bataryada kayıp yok. Bunlar raporda sınırlılık olarak yer alıyor.

**"Neden İsviçre verisi ve neden 2023–2024?"**
Hane bazında veriye ihtiyacımız var, çünkü üyelik çıkarımı tek bir hanenin eğitim verisinde olup olmadığını soruyor. Bu veri seti her hane için 15 dakikalık şebekeden çekilen ve şebekeye verilen enerjiyi, sayacın arkasındaki büyük cihazları (ısı pompası, araç şarjı) ve dinamik şebeke tarifesi dahil gerçek tarifeleri içeriyor. Temmuz 2026'da yayımlandı ve tam olarak 2023 ile 2024'ü kapsıyor: bir yılı eğitim, diğerini test için kullanıyoruz. Ausgrid 2010–2013 gibi eski açık veri setlerinde ne bugünün yükleri ne de bugünün tarifeleri var.
