import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


#veri çekme ve ilk inceleme
df = pd.read_csv("healthcare-dataset-stroke-data.csv")
print(df.head())
df.info()
print(df.describe())


#gereksiz veriler temizlendi --> id sadece hasta numarası olduğu için inme analizinde gerekli değildir
df = df.drop("id", axis=1)


#eksik bmi değerleri diğer bmi değerlerinin ortalamasıyla dolduruldu
df["bmi"] = df["bmi"].fillna(df["bmi"].median())
print("\nEksik Değer Kontrolü:\n", df.isnull().sum())


#terimleri Türkçeleştirme
turkce_isimler = {
    "age": "Yaş",
    "avg_glucose_level": "Ortalama Kan Şekeri",
    "bmi": "Vücut Kitle İndeksi (BMI)",
    "hypertension": "Hipertansiyon",
    "heart_disease": "Kalp Hastalığı",
    "stroke": "İnme",
    "gender_Male": "Cinsiyet: Erkek",
    "gender_Other": "Cinsiyet: Diğer",
    "ever_married_Yes": "Evlilik: Evli",
    "work_type_Private": "İş: Özel Sektör",
    "work_type_Self-employed": "İş: Serbest Meslek",
    "work_type_children": "İş: Çocuk",
    "work_type_Never_worked": "İş: Hiç Çalışmamış",
    "Residence_type_Urban": "Yaşam Yeri: Şehir",
    "smoking_status_formerly smoked": "Sigara: Eskiden İçmiş",
    "smoking_status_never smoked": "Sigara: Hiç İçmemiş",
    "smoking_status_smokes": "Sigara: İçiyor",
}

cinsiyet_isimleri = {
    "Female": "Kadın",
    "Male": "Erkek",
    "Other": "Diğer",
}


#tek pencerede 3 grafik
fig, axes = plt.subplots(
    1, 3, figsize=(21, 6), gridspec_kw={"width_ratios": [1, 1, 1.35]})

#yaşa göre inme dağılımı grafiği
axes[0].hist(df["age"], bins=20, edgecolor="black")
axes[0].set_title("Hastaların Yaş Dağılımı")
axes[0].set_xlabel("Yaş")
axes[0].set_ylabel("Kişi Sayısı")

#cinsiyete göre inme görülme oranı grafiği
cinsiyet_orani = df.groupby("gender")["stroke"].mean().rename(index=cinsiyet_isimleri)
cinsiyet_orani.plot(kind="bar", color=["steelblue", "salmon", "gray"], ax=axes[1])
axes[1].set_title("Cinsiyete Göre İnme Oranı")
axes[1].set_xlabel("Cinsiyet")
axes[1].set_ylabel("İnme Oranı")
axes[1].tick_params(axis="x", rotation=0)

#sayısal sütunlar arasında korelasyon görafiği
korelasyon = df.corr(numeric_only=True).rename(index=turkce_isimler, columns=turkce_isimler)
sns.heatmap(korelasyon, annot=True, cmap="coolwarm", fmt=".2f", ax=axes[2])
axes[2].set_title("Sayısal Sütunlar Arası Korelasyon")
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=35, ha="right")
axes[2].set_yticklabels(axes[2].get_yticklabels(), rotation=0)

plt.subplots_adjust(wspace=0.85, bottom=0.22, right=0.96, left=0.05)
plt.savefig("eda_grafikleri.png", dpi=150, bbox_inches="tight")


#Metin Sütunlarını Sayıya Çevirme ve Veriyi İkiye Bölme
 
#drop_first=True ile gereksiz tekrar sütunları silinir
df = pd.get_dummies(df, drop_first=True)
X = df.drop("stroke", axis=1)
y = df["stroke"]


#stratify=y ile eğitim ve test sınıfında inme oranı aynı kalır
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nEğitim seti inme oranı:", round(y_train.mean(), 4))
print("Test seti inme oranı:", round(y_test.mean(), 4))


#model değerlendirme fonksiyonu
sonuclar = []

def degerlendir(deney_adi, model):
    model.fit(X_train, y_train)
    tahminler = model.predict(X_test)
    cm = confusion_matrix(y_test, tahminler)
    tn, fp, fn, tp = cm.ravel()

    dogruluk = round(accuracy_score(y_test, tahminler), 4)
    duyarlilik = round(tp / (tp + fn), 4)
    ozgulluk = round(tn / (tn + fp), 4)

    sonuclar.append({
        "Deney": deney_adi,
        "Doğruluk": dogruluk,
        "Duyarlılık": duyarlilik,
        "Özgüllük": ozgulluk,
        "Yakalanan Hasta": tp,
        "Kaçırılan Hasta": fn,
    })

    print(f"\n--- {deney_adi} ---")
    print("Doğruluk (Accuracy):", dogruluk)
    print("Duyarlılık (Sensitivity / Recall):", duyarlilik)
    print("Özgüllük (Specificity):", ozgulluk)
    print("Karışıklık Matrisi:\n", cm)


#DENEYLER (Baseline ve Dengeli Modeller)

model_lr = LogisticRegression(max_iter=1000, random_state=42)
degerlendir("1. Deney: Lojistik Regresyon (Baseline)", model_lr)


#inme vakaları azınlıkta olduğu için class_weight="balanced" ile pozitif sınıfa ağırlık verildi
model_lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
degerlendir("2. Deney: Lojistik Regresyon (Balanced)", model_lr_bal)

model_dt = DecisionTreeClassifier(class_weight="balanced", random_state=42)
degerlendir("3. Deney: Karar Ağacı (Balanced)", model_dt)

model_rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
degerlendir("4. Deney: Random Forest (Balanced)", model_rf)


# tek bir bölünmeye bağlı kalmamak için recall üzerinden 5 katlı çapraz doğrulama
cv_lr = cross_val_score(model_lr_bal, X, y, cv=5, scoring="recall")
cv_rf = cross_val_score(model_rf, X, y, cv=5, scoring="recall")
print("\n--- 5 Katlı Çapraz Doğrulama (Ortalama Recall) ---")
print("Lojistik Regresyon (Balanced) CV Recall:", round(cv_lr.mean(), 4))
print("Random Forest (Balanced) CV Recall:", round(cv_rf.mean(), 4))


#eşik ayarı(threshold tuning) - hasta kaçırmak daha maliyetli olduğu için karar eşiği 0.50'den 0.30'a çekildi
olasiliklar = model_lr_bal.predict_proba(X_test)[:, 1]
esik = 0.30
esik_tahmin = (olasiliklar >= esik).astype(int)

cm_esik = confusion_matrix(y_test, esik_tahmin)
tn, fp, fn, tp = cm_esik.ravel()
print(f"\n--- 5. Deney: Lojistik Regresyon (Balanced, Eşik={esik}) ---")
print("Doğruluk (Accuracy):", round(accuracy_score(y_test, esik_tahmin), 4))
print("Duyarlılık (Sensitivity / Recall):", round(tp / (tp + fn), 4))
print("Özgüllük (Specificity):", round(tn / (tn + fp), 4))
print("Karışıklık Matrisi:\n", cm_esik)


#özet tablo
sonuclar.append({
    "Deney": f"5. Deney: Lojistik Regresyon (Balanced, Eşik={esik})",
    "Doğruluk": round(accuracy_score(y_test, esik_tahmin), 4),
    "Duyarlılık": round(tp / (tp + fn), 4),
    "Özgüllük": round(tn / (tn + fp), 4),
    "Yakalanan Hasta": tp,
    "Kaçırılan Hasta": fn,
})

print("\n=== TÜM DENEYLERİN ÖZET TABLOSU ===")
print(pd.DataFrame(sonuclar).to_string(index=False))


#özellik önemi grafiği (random forest)
onem = pd.Series(model_rf.feature_importances_, index=X.columns).rename(turkce_isimler)
onem = onem.sort_values(ascending=True)

plt.figure(figsize=(9, 6))
onem.tail(10).plot(kind="barh", color="steelblue")
plt.title("Random Forest - En Önemli 10 Özellik")
plt.xlabel("Önem Skoru")
plt.tight_layout()
plt.savefig("ozellik_onemi.png", dpi=150)


#hata analizi - yanlış tahmin edilen 5 hastayı gösterir
sonuc_tablosu = X_test.copy()
sonuc_tablosu["gercek"] = y_test.values
sonuc_tablosu["tahmin"] = esik_tahmin
hatalilar = sonuc_tablosu[sonuc_tablosu["gercek"] != sonuc_tablosu["tahmin"]]

print("\n--- Yanlış Tahmin Edilen İlk 5 Hasta ---")
print(hatalilar.head(5))


#her iki grafik penceresini aynı anda göster
plt.show()