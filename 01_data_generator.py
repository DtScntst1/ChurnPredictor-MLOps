import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import time

print("Hedef: 5,000 satirlik Sentetik Musteri Verisi (Churn) uretiliyor...")

num_customers = 5000

# Rastgele veri uretimi
data = {
    'customer_id': range(1, num_customers + 1),
    'age': np.random.randint(18, 80, size=num_customers),
    'tenure_months': np.random.randint(1, 72, size=num_customers),
    'monthly_charges': np.round(np.random.uniform(20.0, 150.0, size=num_customers), 2),
    'num_support_tickets': np.random.randint(0, 10, size=num_customers),
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=num_customers, p=[0.5, 0.3, 0.2]),
}

df = pd.DataFrame(data)

# Total charges mantikli bir sekilde hesaplansin
df['total_charges'] = df['tenure_months'] * df['monthly_charges']

# Churn (Ayrilma) ihtimalini belirleyen yapay zeka mantigi:
# - Ay bazli anlasmali olanlar daha cok iptal eder
# - Cok destek talebi acanlar mutsuzdur, daha cok iptal eder
# - Yeni uyeler daha cok iptal eder
churn_prob = np.zeros(num_customers)
churn_prob += np.where(df['contract_type'] == 'Month-to-month', 0.3, 0.0)
churn_prob += np.where(df['num_support_tickets'] > 4, 0.4, 0.0)
churn_prob += np.where(df['tenure_months'] < 6, 0.2, 0.0)

# Rastgelelik ekleyelim
random_noise = np.random.uniform(0, 0.2, size=num_customers)
final_prob = churn_prob + random_noise

# Eger olasilik 0.6'dan buyukse musteri sirketi terk etmis (Churn = 1) sayilir
df['churn'] = (final_prob > 0.6).astype(int)

print(f"{num_customers} satir musteri verisi hazir! Toplam terk eden (Churn) musteri sayisi: {df['churn'].sum()}")
print("Baglanti kuruluyor: Docker MySQL...")

# Veritabani baglantisi (Daha once olusturdugumuz ecommerce_ml veritabanini kullaniyoruz)
engine = create_engine("mysql+pymysql://root:mahsun123@127.0.0.1:3307/ecommerce_ml")

start_time = time.time()
print("Veriler MySQL'e 'customers' tablosu olarak aktariliyor...")

df.to_sql(name='customers', con=engine, if_exists='replace', index=False)

end_time = time.time()
print(f"Basarili! Veriler {round(end_time - start_time, 2)} saniyede MySQL'e yazildi!")
