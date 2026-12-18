> **Bu bir eğitim projesidir, tıbbi karar aracı değildir.**

# İnme Riski Tahmini

## Problem
Hastaların demografik ve klinik verilerini kullanarak inme (`stroke`) riskini tahmin etmek ve dengesiz veri setinde hasta kaçırma oranını azaltan modelleri karşılaştırmak.

## Veri ve Kaynak
- **Veri seti:** Stroke Prediction Dataset (Kaggle, `fedesoriano`) — 5.110 hasta, 12 sütun (`id` çıkarıldı, hedef sütun `stroke`).
- Eksik 201 `bmi` değeri medyan ile dolduruldu; kategorik sütunlar `pd.get_dummies(drop_first=True)` ile sayısallaştırıldı.

## Yöntem
- Stratified train/test ayrımı (%80 eğitim / %20 test, `random_state=42`)
- Modeller: Lojistik Regresyon (baseline ve `class_weight="balanced"`), Karar Ağacı, Random Forest
- 5 katlı çapraz doğrulama (Recall)
- Eşik ayarı (`0.30`) ve yanlış tahmin edilen 5 hastanın incelenmesi

## Grafikler
[eda_grafikleri.png]
[ozellik_onemi.png]

## Sonuç Tablosu
=== TÜM DENEYLERİN ÖZET TABLOSU ===
                                            Deney  Doğruluk  Duyarlılık  Özgüllük  Yakalanan Hasta  Kaçırılan Hasta
          1. Deney: Lojistik Regresyon (Baseline)    0.9521        0.02    1.0000                1               49
          2. Deney: Lojistik Regresyon (Balanced)    0.7456        0.80    0.7428               40               10
                 3. Deney: Karar Ağacı (Balanced)    0.9315        0.10    0.9743                5               45
               4. Deney: Random Forest (Balanced)    0.9374        0.10    0.9805                5               45
5. Deney: Lojistik Regresyon (Balanced, Eşik=0.3)    0.6106        0.84    0.5988               42                8


## Karışıklık Matrisi Yorumu
İlk modelde (Lojistik Regresyon Baseline) doğruluk %95,21 çıktı ama karışıklık matrisine bakınca 50 gerçek inme hastasından sadece 1'ini yakaladığı, 49'unu kaçırdığı görüldü. Bunun sebebi veri setinde inme geçiren kişi sayısının sağlıklı olanlara göre çok az olması. `class_weight="balanced"` ve eşik ayarı (`0.30`) ekleyince doğruluk biraz düşse de yakalanan hasta sayısı belirgin şekilde arttı; hasta kaçırmamak daha önemli olduğu için bu denge daha mantıklı bir sonuç verdi.

## Sınırlılıklar
- Veri setinde inme vakaları (~%5) sağlıklı vakalara göre oldukça azdır.
- Eğitim amaçlı bir çalışmadır; klinik karar desteği yerine geçmez.

## Nasıl Çalıştırılır?
```bash
pip install -r requirements.txt
python inme_tahmini.py