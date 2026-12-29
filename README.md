# HotelScope — FET445

[Türkçe sunum · MP4 · 02:32](presentation/AnasKassar_22040101102_22040101163_23040301013_HotelScope_FET445_Presentation.mp4?raw=true) · [Proje raporu](report/AnasKassar_22040101102_22040101163_23040301013_HotelScope_FET445_ProjectReport.pdf) · [Proje önerisi](report/AnasKassar_22040101102_HotelScope_FET445_ProjectOutline.pdf) · [Test sonuçları](results/test.csv)

Rezervasyon anında bilinen bilgilerle iptalleri tahmin ettik. Üç katlı çapraz doğrulamada tüm uygun sütunlarla eğitilen gradyan artırma modeli en yüksek ortalama F1 puanını aldı. Ayrılan 23.853 rezervasyonda model, 8.832 iptalin 7.702’sini yakaladı ve 3.519 yanlış alarm verdi. Test F1 puanı 0,768 oldu.

| Sıra | Ekip üyesi | Öğrenci no | Defterde incelenen yol |
| --- | --- | --- | --- |
| 1 | [Anas Kassar](AnasKassar_22040101102_22040101163_23040301013_HotelScope_FET445_1.ipynb) | 22040101102 | ANOVA F, ortak sonuç denetimi, maliyet senaryosu ve hata analizi |
| 2 | [Youssef Ellhadir Elkhadiri](YoussefEllhadirElkhadiri_22040101102_22040101163_23040301013_HotelScope_FET445_2.ipynb) | 22040101163 | RFE, katlar arası kararlılık ve orman derinliği |
| 3 | [Obada Alghourani](ObadaAlghourani_22040101102_22040101163_23040301013_HotelScope_FET445_3.ipynb) | 23040301013 | L1, katsayı seyrekliği ve otel türü kırılımları |

## Kurulum

ZIP dosyasını önce kısa bir dizine çıkarın. Python 3.12 ile proje kökünde sanal ortam oluşturun. Windows PowerShell örneği aşağıdadır.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name hotelscope445 --display-name "HotelScope FET445"
```

Jupyter veya VS Code içinde HotelScope FET445 çekirdeğini seçin. Jupyter arayüzü kurulu değilse aynı ortama jupyterlab ekleyin. Defterlerin çalışma dizini, experiment.py ile aynı dizindir. Defterleri 1, 2 ve 3 sırasıyla baştan sona çalıştırın. Her defter diğerinden bağımsız açılır. Göreli dosya yolları kullanılır. Tek başına bir ipynb yerine proje klasörünün tamamını saklayın.

## İki çalıştırma biçimi

1. Standart çalıştırma her defterde eğitim verisi üzerinde ilgili seçiciyi ve beş model ailesini yeniden kurar. Tam eğitim bölümünün uyum puanlarını ve sürelerini ayrıca ölçer. Seçilen tüm sütunlar, grup ayrımı ve 3 katın dört ölçütü kontrol edilir. Model aramasının saklanan 9 adayını ve sonuçlarını gösterir. Defterdeki YENIDEN_EGIT değerini True yaparsanız aynı bireysel model araması yeniden çalışır. Bu adım yeni bir test puanı üretmez.
2. Tüm sonuçları sıfırdan üretmek için ortamın Python çalıştırıcısıyla aşağıdaki komutu kullanın. İşlem birkaç dakika veya daha uzun sürebilir. Yeni çalışma klasörü proje dizininin yanında oluşturulur. Orijinal sonuçlar korunur.

```powershell
.\.venv\Scripts\python.exe reproduce.py
```

Sıra şöyledir. experiment.py ham verinin özetini ve bölmeyi doğrular, her yol için GridSearchCV çalıştırır ve finalistleri kaydeder. explore.py sözlük ve eğitim grafiklerini üretir. evaluate.py önceden kaydedilen kararı denetler, eğitim içi permütasyon önemini ölçer, test tahminlerini bir kez hesaplar. summarize.py sonuç tablolarını ve grafikleri oluşturur. Yeni çalışma dizinindeki defterleri tekrar çalıştırarak çıktı hücrelerini yenileyin. Eğitim süreleri makineye göre değişir. Önceden hazırlanmış Word, PDF ve video deney komutuyla değiştirilmez.

## Veri ve kaynaklar

[Hotel Booking Demand veri dosyası](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) pakette data/hotel_bookings.csv yolundadır. Gerekiyorsa aynı CSV dosyasını yeniden indirin ve satır sırasını veya satır sonlarını değiştirmeden bu yola koyun. Kaynak dosyanın SHA-256 özeti 7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06 olarak doğrulanır.

[1] N. Antonio, A. de Almeida ve L. Nunes, “Hotel booking demand datasets,” Data in Brief, c. 22, ss. 41–49, 2019. [Kaynak yayın ve CC BY 4.0 lisansı](https://doi.org/10.1016/j.dib.2018.11.126). Kaynak tablolardaki otel türleri tek CSV içinde birleştirilmiştir.

[2] F. Pedregosa vd., “Scikit-learn: Machine Learning in Python,” JMLR, c. 12, ss. 2825–2830, 2011. [Yayın](https://jmlr.org/papers/v12/pedregosa11a.html).

data/veri_sozlugu.csv dosyasında 32 ham alanın açıklaması, rolü, birimi veya kategorileri, eksik yüzdeleri ve çıkarılma nedeni bulunur. Uzun kategori listeleri data/kategori_listesi.csv içindedir. data/fields.csv yalnızca sözlüğü üretmede kullanılan alan tanımlarıdır.

## Deney protokolü

- Tohum 445. Hedef is_canceled = 1. Aynı 21 kullanılabilir girdiye sahip satırlar aynı grupta tutulur. Sonuç sütunları grup anahtarına dahil değildir. Ortak tabakalı grup ayrımında ilk beşli kat test olarak tutulur. Kalan veride üç ortak kat vardır. results/split.csv, sıfırdan başlayan ham satır numarasını, grup kodunu ve katı saklar. Test kodu −1’dir.
- Her eğitim katı ayrı medyan, ölçek, kategori ve seçim öğrenir. ANOVA F ilk 40, RFE son 55, L1 en fazla 70 kodlanmış sütun kullanır. ALL izin verilen tüm sütunları korur. results altındaki features.csv son ekli dosyalarda 0, 1, 2 katları ve son eğitim seçimi refit yer alır.
- Her yolda çoğunluk, lojistik regresyon, karar ağacı, rastgele orman ve histogram tabanlı gradyan artırma denenir. Öğrenen modellerde dengeli sınıf ağırlıkları kullanılır. Her yol 9 aday × 3 kat içerir. Tam arama 108 kat eğitimi ve 4 finalist eğitimi yapar. Sütun seçimi için gereken iç eğitimler bu sayıya dahil değildir.
- Birincil ölçüt iptal F1’idir. Kesinlik, duyarlılık ve ROC AUC ortak yardımcı ölçütlerdir. Karar eşiği 0,50’dir. Seçim yuvarlanmamış eğitim ÇD F1 ortalamasına dayanır. Standart sapma üç katın anakütle standart sapmasıdır. Eğitim süresi sütunu GridSearchCV mean_fit_time değeridir. Dönüşüm önbelleği nedeniyle saf model sürelerini karşılaştırmaz.
- results/frozen.json dört finalisti ve genel kararı testten önce sabitler. Her finalist için aynı ayrılmış bölümde bir kere tahmin alınır. Ana seçim testten sonra değiştirilmez. Daha önce aynı ham veriyle pilot çalışma yapılmıştır. Bu sonuçlar yeni bir otelde bağımsız doğrulama anlamına gelmez.
- results/team.csv, 20 model-yol satırını ve yalnızca finalistlerin test skorlarını verir. results/test.csv, results/groups.csv ve results/importance.csv sırasıyla son puanları, hata kırılımlarını ve eğitim içi permütasyon önemini içerir. Dört tahmin dosyası model seçmek için kullanılmaz.

## Önceki çalışma

[Arşiv](archive/pilot) ilk deneyi içerir. Bu deneyin veri ayrımı ve sonuçları farklıdır. FET445 değerlendirmesi için kök dizindeki üç defteri, `results` klasörünü ve yukarıdaki raporu kullanın.
