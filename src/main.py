import pandas as pd
from pathlib import Path

#Verisetini alma ve kontroller
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Rice_Cammeo_Osmancik.csv"

df = pd.read_csv(DATA_PATH)

print(df.head())
print(df.info())
print(df["Class"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


#Sınıf dağılım grafiği
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Class")
plt.title("Pirinç Türlerinin Dağılımı")
plt.savefig(BASE_DIR / "outputs" / "figures" / "class_distribution.png")
plt.show()


#Korelasyon grafiği
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Özellikler Arası Korelasyon")
plt.savefig(BASE_DIR / "outputs" / "figures" / "correlation_heatmap.png")
plt.show()


#Özellikler ve hedef değişken ayırma
X = df.drop("Class", axis=1)
y = df["Class"]


#Sınıf isimlerini sayısal değere dönüştme
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)


#Eğitim-test ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


#Verileri ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


#Modeller
models = {
    "Lojistik Regresyon": LogisticRegression(max_iter=1000),
    "K-En Yakın Komşu": KNeighborsClassifier(n_neighbors=5),
    "Karar Ağacı": DecisionTreeClassifier(random_state=42),
    "Rastgele Orman": RandomForestClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "Destek Vektör Makineleri": SVC(),
    "Yapay Sinir Ağı": MLPClassifier(max_iter=1000, random_state=42)
}


#Modelleri eğitme ve sonuçlar
results = []

for model_name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    })


#Sonuç tablosu
results_df = pd.DataFrame(results)
print("\nModel Sonuçları:")
print(results_df)


#Sonuçları CSV olarak kaydetme
results_df.to_csv(BASE_DIR / "outputs" / "results.csv", index=False)


#Sonuçları grafikle gösterme
plt.figure(figsize=(10, 5))
sns.barplot(data=results_df, x="Model", y="Accuracy")
plt.xticks(rotation=30, ha="right")
plt.title("Modellerin Doğruluk Oranları")
plt.tight_layout()
plt.savefig(BASE_DIR / "outputs" / "figures" / "model_accuracy.png")
plt.show()


#Confusion Matrix
best_model = LogisticRegression(max_iter=1000)
best_model.fit(X_train_scaled, y_train)
y_pred_best = best_model.predict(X_test_scaled)

plt.figure(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_best,
    display_labels=label_encoder.classes_,
    cmap="Blues"
)
plt.title("Lojistik Regresyon Confusion Matrix")
plt.tight_layout()
plt.savefig(BASE_DIR / "outputs" / "figures" / "confusion_matrix_logistic_regression.png")
plt.show()

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nÖzellik Önem Değerleri:")
print(feature_importance)

feature_importance.to_csv(
    BASE_DIR / "outputs" / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(8, 5))
sns.barplot(data=feature_importance, x="Importance", y="Feature")
plt.title("Özellik Önem Değerleri - Random Forest")
plt.tight_layout()
plt.savefig(BASE_DIR / "outputs" / "figures" / "feature_importance.png")
plt.show()

scaling_models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(),
    "Lojistik Regresyon": LogisticRegression(max_iter=1000),
    "Yapay Sinir Ağı": MLPClassifier(max_iter=1000, random_state=42)
}

scaling_results = []

for model_name, model in scaling_models.items():
    # Ölçeklendirme olmadan
    model.fit(X_train, y_train)
    y_pred_no_scaled = model.predict(X_test)

    # Ölçeklendirme ile
    model.fit(X_train_scaled, y_train)
    y_pred_scaled = model.predict(X_test_scaled)

    scaling_results.append({
        "Model": model_name,
        "Ölçeklendirme Yok": accuracy_score(y_test, y_pred_no_scaled),
        "Ölçeklendirme Var": accuracy_score(y_test, y_pred_scaled)
    })

scaling_df = pd.DataFrame(scaling_results)

print("\nÖlçeklendirme Etkisi:")
print(scaling_df)

scaling_df.to_csv(
    BASE_DIR / "outputs" / "scaling_comparison.csv",
    index=False
)

scaling_df_melted = scaling_df.melt(
    id_vars="Model",
    value_vars=["Ölçeklendirme Yok", "Ölçeklendirme Var"],
    var_name="Durum",
    value_name="Accuracy"
)

plt.figure(figsize=(9, 5))
sns.barplot(data=scaling_df_melted, x="Model", y="Accuracy", hue="Durum")
plt.title("Ölçeklendirme Etkisinin Model Başarılarına Etkisi")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(BASE_DIR / "outputs" / "figures" / "scaling_effect.png")
plt.show()