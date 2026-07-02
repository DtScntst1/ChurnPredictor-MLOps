import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import joblib
import time

print("Yeni Müşteri Verileri Üretiliyor (1.000 Kişi)...")
num_new = 1000
data = {
    'customer_id': range(5001, 5001 + num_new),
    'age': np.random.randint(18, 80, size=num_new),
    'tenure_months': np.random.randint(1, 72, size=num_new),
    'monthly_charges': np.round(np.random.uniform(20.0, 150.0, size=num_new), 2),
    'num_support_tickets': np.random.randint(0, 10, size=num_new),
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=num_new, p=[0.5, 0.3, 0.2]),
}
df_new = pd.DataFrame(data)
df_new['total_charges'] = df_new['tenure_months'] * df_new['monthly_charges']

# Modeli ve egitim asamasindaki kolon yapisini yukle
print("Yapay Zeka Modeli (model.pkl) Yukleniyor...")
model_path = 'D:/mahsu/OneDrive/Masaüstü/Deneme_Antigravity/ChurnPredictor_MLOps/model.pkl'
model = joblib.load(model_path)

# Veriyi egitimdeki gibi on isleme (One-Hot Encoding) sok
X_new = df_new.drop(columns=['customer_id'])
X_new = pd.get_dummies(X_new, columns=['contract_type'], drop_first=True)

# Egitimde kullanilan sutunlari (özellikleri) modele uydurmak icin eksik sutunlari ekle
expected_columns = model.feature_names_in_
for col in expected_columns:
    if col not in X_new.columns:
        X_new[col] = 0
X_new = X_new[expected_columns]

print("Yapay Zeka Tahminleri Yapiyor (Müşteriler İptal Edecek mi?)...")
predictions = model.predict(X_new)
probabilities = model.predict_proba(X_new)[:, 1] # Churn (1) olma olasiligi

# Sonuclari orjinal tabloya ekle
df_new['churn_prediction'] = predictions
df_new['churn_probability_percent'] = np.round(probabilities * 100, 2)

# Sonuclari MySQL'e yaz
print("Tahminler Docker MySQL'deki 'churn_predictions' tablosuna yaziliyor...")
engine = create_engine("mysql+pymysql://root:mahsun123@127.0.0.1:3307/ecommerce_ml")
df_new.to_sql(name='churn_predictions', con=engine, if_exists='replace', index=False)

print(f"Basarili! Toplam {df_new['churn_prediction'].sum()} müşterinin iptal etme riski yüksek.")
print("Lütfen DBeaver üzerinden 'churn_predictions' tablosunu kontrol edin!")
