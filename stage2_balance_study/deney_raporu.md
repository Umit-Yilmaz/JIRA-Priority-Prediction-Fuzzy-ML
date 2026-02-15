# Deneysel Sonuç Raporu: JIRA Öncelik Tahmini

## Proje Özeti
Bu projede, JIRA hata kayıtlarının (issue) öncelik düzeylerini (`Priority`) tahmin etmek için Makine Öğrenmesi ve Bulanık Mantık (Fuzzy Logic) yaklaşımları test edilmiştir.

## Veri Seti ve Ön İşleme
- **Veri Kaynağı**: `jira_data_INFUS.xls`
- **Hedef Değişken**: `PRIORITY` (5 Sınıf: Blocker, Critical, Major, Minor, Trivial)
- **Kullanılan Öznitelikler**:
    - **Metin**: `SUMMARY` ve `DESCRIPTION` alanları birleştirilip TF-IDF ile vektörleştirildi.
    - **Bulanık Özellikler**: `description_length` ve `summary_length` üzerinden Üçgen Üyelik Fonksiyonları (Low, Medium, High) ile bulanık özellikler türetildi.

## Deney 1: Dengesiz Veri Seti (Imbalanced)
İlk deneyde veri seti olduğu gibi kullanıldı (sınıflar arası dengesizlik mevcut).

| Model | Doğruluk (Accuracy) | Yorum |
| :--- | :--- | :--- |
| **Baseline (Sadece Metin)** | %81.23 | Model çoğunluk sınıfını tahmin etmeye meyilli. |
| **Fuzzy Logic (Metin + Fuzzy)** | %81.31 | Çok küçük bir iyileşme (+%0.08). |

## Deney 2: Dengeli Veri Seti (Balanced - Undersampling)
Sınıf dengesizliğini gidermek için **Random Undersampling** uygulandı. Her sınıftan eşit sayıda (~977) örnek alındı. Ayrıca boş `DESCRIPTION` alanları temizlendi.

### 1. Karşılaştırma Sonuçları
| Model | Doğruluk | Yorum |
| :--- | :--- | :--- |
| **Baseline** | %54.17 | Veri kaybı ve zorlaşan problem nedeniyle düşüş. |
| **Fuzzy Logic** | **%57.27** | **+%3.1 Artış**. Veri azaldığında Fuzzy özellikler modele belirgin katkı sağladı. |

### 2. LazyPredict ile Model Kıyaslaması (Top 3)
Farklı algoritmaların performansı test edildi (Balanced veri üzerinde).

| Model | Doğruluk | F1 Skoru | Süre (sn) |
| :--- | :--- | :--- | :--- |
| **XGBClassifier** | %53 | 0.59 | 11.33 |
| **RandomForestClassifier** | %52 | 0.58 | 6.70 |
| **ExtraTreesClassifier** | %51 | 0.56 | 12.08 |

*Not: Ağaç tabanlı (Tree-based) modeller, Lineer modellere göre daha başarılı oldu.*

## Sonuç ve Değerlendirme
1.  **Dengesiz vs Dengeli**: Dengesiz veride yüksek doğruluk (%81) yanıltıcıydı çünkü model çoğunluk sınıfını ezberliyordu. Dengeli veride (%54-57) modelin gerçek öğrenme performansı ortaya çıktı. Rastgele tahminin %20 olduğu bir senaryoda %57 başarı, modelin öğrendiğini gösterir.
2.  **Fuzzy Logic Katkısı**: Özellikle veri sayısının az olduğu ve problemin zorlaştığı dengeli set senaryosunda, Bulanık Mantık öznitelikleri model başarısını **%3 puan** artırdı. Bu, metin tek başına yetersiz kaldığında yapısal özelliklerin (uzunluk, karmaşıklık vb.) önemini kanıtlamaktadır.
3.  **Model Seçimi**: XGBoost ve Random Forest en kararlı modeller olarak öne çıkmıştır.

## Dosyalar
- **Kodlar**: `src/` dizini altında (`preprocessing.py`, `train.py`, `fuzzy_logic.py`).
- **Sonuçlar**: `experiments/` dizini altında CSV ve görseller.
