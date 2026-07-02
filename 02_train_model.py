import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("MySQL'den Egitim Verisi Cekiliyor...")
engine = create_engine("mysql+pymysql://root:mahsun123@127.0.0.1:3307/ecommerce_ml")
df = pd.read_sql("SELECT * FROM customers", engine)

print(f"Toplam Veri Sayisi: {df.shape[0]}")

# Veri On isleme (Preprocessing)
# 'customer_id' egitimde kullanilmaz
X = df.drop(columns=['customer_id', 'churn'])
y = df['churn']

# Kategorik verileri (contract_type) sayilara (One-Hot Encoding) ceviriyoruz
X = pd.get_dummies(X, columns=['contract_type'], drop_first=True)

# Veriyi Egitim (%80) ve Test (%20) olarak ayiriyoruz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Yapay Zeka (Random Forest) Egitiliyor. Lutfen bekleyin...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Modeli Test Edelim
predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)

print(f"\nModel Egitimi Tamamlandi! Dogruluk (Accuracy): %{acc * 100:.2f}")
print("Detayli Rapor:")
print(classification_report(y_test, predictions))

# Modeli kaydet (Deploy etmek icin)
model_path = 'D:/mahsu/OneDrive/Masaüstü/Deneme_Antigravity/ChurnPredictor_MLOps/model.pkl'
joblib.dump(model, model_path)
print(f"Model basariyla kaydedildi: {model_path}")
