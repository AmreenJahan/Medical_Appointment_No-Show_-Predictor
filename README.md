🏥 Medical Appointment No-Show Predictor

An end-to-end Machine Learning system that predicts whether a patient will miss a scheduled medical appointment. The project includes data preprocessing, feature engineering, model training, evaluation, and a fully interactive Streamlit web application.

📁 Project Structure
Medical_Appointment_No_Show_Predictor/
├── .streamlit/
│   └── config.toml
├── app/
│   └── streamlit_app.py
├── data/
│   ├── processed_data.csv
│   └── raw_data.csv
├── models/
│   ├── encoders.pkl
│   ├── feature_names.pkl
│   ├── neighbourhoods.pkl
│   └── trained_model.pkl
├── notebooks/
│   └── eda.ipynb
├── outputs/
│   ├── plots/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── prediction.py
│   └── utils.py
├── main.py
├── run_app.bat
├── requirements.txt
└── .gitignore
🎯 Objective

To predict whether a patient will show up or miss a medical appointment using machine learning techniques, and provide healthcare providers with risk-based insights for better scheduling decisions.

📊 Dataset
Source: Kaggle No-Show Appointments Dataset
Contains patient demographics, appointment details, and attendance history
Target variable: No-show (converted to binary classification)
🧠 Machine Learning Pipeline
1. Data Preprocessing
Handling missing values and duplicates
Date-time conversions
Encoding categorical variables
Cleaning inconsistent data
2. Feature Engineering
Appointment lead time
Age grouping
Day of week extraction
Encoding neighbourhood and categorical features
3. Model Training
Logistic Regression
Random Forest
Decision Tree
XGBoost (optional)

Best model selected based on Recall + F1-score

📈 Evaluation Metrics
Accuracy
Precision
Recall
F1-score
Confusion Matrix
🔍 Key Insights
Longer waiting time increases no-show probability
SMS reminders improve attendance
Age and neighbourhood strongly influence attendance behavior
Certain demographic groups show higher risk patterns
🌐 Streamlit Web App

Run the application locally:

streamlit run app/streamlit_app.py
Features:
Patient input form
Real-time prediction
Probability score
Risk classification:
🟢 Low Risk
🟡 Medium Risk
🔴 High Risk
🚀 Run Project
Install dependencies:
pip install -r requirements.txt
Run full pipeline:
python main.py
Launch app (Windows):
run_app.bat
🛠 Tech Stack
Python
Pandas, NumPy
Scikit-learn
Matplotlib, Seaborn
XGBoost
Streamlit
Joblib
