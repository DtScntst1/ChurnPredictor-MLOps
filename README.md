# 📉 Customer Churn Prediction (MLOps Project)

## 📌 Project Overview
This project is an end-to-end Machine Learning Operations (MLOps) pipeline that predicts whether a customer will cancel their subscription (Churn). It demonstrates a complete Data Science workflow, from synthetic data generation to model training, evaluation, and database integration.

## 🛠️ Technology Stack
- **Containerization:** Docker
- **Database:** MySQL (Dockerized)
- **Machine Learning:** Python, Scikit-Learn (Random Forest)
- **Data Engineering:** Pandas, SQLAlchemy, Numpy
- **IDE & Database Client:** VSCode, DBeaver

## 🚀 Pipeline Architecture
1. **Data Ingestion (`01_data_generator.py`)**
   - Generates 5,000 realistic synthetic customer records.
   - Pushes the raw data directly to a Dockerized MySQL database.
2. **Model Training (`02_train_model.py`)**
   - Fetches the raw data from MySQL.
   - Preprocesses categorical data (One-Hot Encoding).
   - Trains a `RandomForestClassifier` (achieving ~99% accuracy on synthetic data).
   - Saves the trained model as `model.pkl`.
3. **Prediction & Analytics (`03_predict.py`)**
   - Simulates 1,000 *new* unseen customers.
   - Uses the saved model to predict their churn probability.
   - Saves the predictions back into MySQL under the `churn_predictions` table for business analysts to query via DBeaver.

## 📊 Business Impact
By identifying customers with a high probability of churning (e.g., >80%), the business can proactively offer discounts or targeted support, significantly reducing revenue loss.

## 👤 Author
Developed by **Mahsun** as part of an Advanced MLOps and Data Science laboratory environment.
