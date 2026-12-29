# HotelScope — FET445

Otel rezervasyon iptallerini makine öğrenmesiyle tahmin eden veri madenciliği projesi.

## Ekip

| Öğrenci | Öğrenci numarası |
|---|---|
| anas kassar | 22040101102 |
| YOUSSEF ELLHADIR ELKHADIRI | 22040101163 |
| Obada Alghourani | 23040301013 |

## Rapor ve proje yapısı

- [Düzenlenebilir Word raporu](14_Template_Aligned/HotelScope_Final_Proje_Raporu.docx)
- [Veri sözlüğü](14_Template_Aligned/HotelScope_Veri_Sozlugu.csv)
- `01_Veri_Tanima.ipynb`, `02_Veri_Bolme.ipynb`: veri inceleme ve bölme açıklamaları.
- `03_EDA`–`10_Temporal_Evaluation`: analiz, ön işleme, model karşılaştırma, ayarlama, eşik seçimi, yorumlama, nihai test ve zamansal deney.
- Klasörlerdeki notebook, CSV, JSON ve PNG dosyaları kayıtlı sonuçları içerir; incelemek için yeniden eğitim gerekmez.
- `07_Threshold_Analysis/decision_policy.joblib`: seçilmiş model ve 0.36 karar eşiği. Yüklemek için aynı bağımlılık sürümleri ve `04_Preprocessing` modülü gerekir.

## Temel sonuçlar

Tamamen aynı kayıtlar aynı bölmede tutuldu; eğitim/doğrulama/test oranları yaklaşık %70/%15/%15'tir. Model seçimi eğitim verisindeki üç katlı grup korumalı çapraz doğrulamayla yapıldı. Eşik eğitim dışı-kat tahminlerinden seçildi.

| Seçilmiş model | Eşik | Test F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.36 | 0.77796 | 0.70890 | 0.86192 | 0.92184 |

Zamansal değerlendirme keşifseldir; bağımsız dış doğrulama değildir. Verilerin ilk rezervasyon anındaki erişilebilirliği tamamen doğrulanmış değildir. Ayrıntılar rapordadır.

## Kurulum ve yeniden üretim

Windows PowerShell ve Python 3.12 kullanılmıştır. Komutları depo kökünde çalıştırın. [Veri indirme ve dosya özeti](data/README.md) bölümüne göre önce `data/hotel_bookings.csv` dosyasını yerleştirin.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
./02_Split_Data.ps1
./03_EDA/run_eda.ps1
.venv/Scripts/python.exe -X utf8 04_Preprocessing/preprocessing.py
.venv/Scripts/python.exe -X utf8 05_Modeling/train_models.py
.venv/Scripts/python.exe -X utf8 06_Model_Tuning/tune_models.py
.venv/Scripts/python.exe -X utf8 07_Threshold_Analysis/analyze_threshold.py
.venv/Scripts/python.exe -X utf8 08_Model_Interpretation/interpret_model.py
.venv/Scripts/python.exe -X utf8 09_Final_Evaluation/evaluate_final.py
.venv/Scripts/python.exe -X utf8 10_Temporal_Evaluation/evaluate_temporal.py
```

Komutlar kayıtlı çıktıları yeniden üretir ve mevcut sonuçların üzerine yazar. Büyük ara veriler ve diğer eğitilmiş modeller yeniden eğitimle oluşturulur. Taşınabilir Python, eski deneme notebook'u, yinelenen HTML raporları ve ZIP arşivleri depoya eklenmemiştir.

## Teslimden önce tamamlanacaklar

- Word raporuna bu depo bağlantısını ekleyin: https://github.com/anaskassar-prog/HotelScope
- Gerçek üye katkılarını, e-postaları, proje takvimini ve teslim tarihini tamamlayın.
- Şablonun istediği en fazla 10 dakikalık sunum videosunu kaydedin; YouTube bağlantısını rapora ekleyin ve MP4 dosyasını teslim gereksinimine uygun paylaşın.
- Son Word düzenlemesinden sonra PDF dışa aktarın; kaynakça ve ekler hariç 6–10 sayfa sınırını kontrol edin. Buradaki Word dosyası düzenlenebilir taslaktır; nihai PDF ve video henüz depoda yoktur.
- Depo özel ise değerlendiren öğretim üyesine erişim verin.
