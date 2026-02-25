# app.py

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
from pathlib import Path

# Initialize the Flask application and enable CORS
app = Flask(__name__)
CORS(app)

# --- Load all saved models and preprocessors ---
try:
    base_dir = Path(__file__).parent
    churn_model = joblib.load(base_dir / 'churn_model.joblib')
    churn_preprocessor = joblib.load(base_dir / 'churn_preprocessor.joblib')
    regression_model = joblib.load(base_dir / 'regression_model.joblib')
    regression_preprocessor = joblib.load(base_dir / 'regression_preprocessor.joblib')
    kmeans_model = joblib.load(base_dir / 'kmeans_model.joblib')
    print("✅ All models and preprocessors loaded successfully!")
except FileNotFoundError:
    print("❌ Error: One or more model files not found. Please run train_all_models.py first.")
    churn_model = None # Set to None to handle errors gracefully

# Define feature sets for each model
class_features = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
reg_features = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember']
cluster_features = ['Age', 'Balance', 'NumOfProducts']

@app.route('/analyze', methods=['POST'])
def analyze():
    if not churn_model:
        return jsonify({'error': 'Models not loaded. Please check server logs.'}), 500

    data = request.get_json()

    try:
        df_full = pd.DataFrame([data])
        df_class = df_full[class_features]
        df_reg = df_full[reg_features]
        df_cluster = df_full[cluster_features]
        
        # --- 1. Clustering Prediction ---
        cluster_prediction = kmeans_model.predict(df_cluster)[0]
        segment_names = {0: "Low-Balance, Active", 1: "High-Value, At-Risk", 2: "Balanced, Mid-Career", 3: "Young, Low-Activity"}
        customer_segment = segment_names.get(cluster_prediction, "General")

        # --- 2. Regression Prediction (Salary Estimation) ---
        reg_processed = regression_preprocessor.transform(df_reg)
        salary_prediction = regression_model.predict(reg_processed)[0]
        
        # --- 3. Classification Prediction (Churn) ---
        df_class['EstimatedSalary'] = salary_prediction
        class_processed = churn_preprocessor.transform(df_class)
        prediction = churn_model.predict(class_processed)[0]
        prediction_proba = churn_model.predict_proba(class_processed)[0]

        if prediction == 1:
            churn_confidence = prediction_proba[1] * 100
            churn_result = {'text': 'LIKELY TO CHURN', 'confidence': f'{churn_confidence:.2f}%', 'status': 'churn'}
        else:
            stay_confidence = prediction_proba[0] * 100
            churn_result = {'text': 'LIKELY TO STAY', 'confidence': f'{stay_confidence:.2f}%', 'status': 'stay'}

        final_response = {
            'clustering': {'segment': customer_segment},
            'regression': {'predicted_salary': f'${salary_prediction:,.2f}'},
            'classification': churn_result
        }
        
        return jsonify(final_response)
    except Exception as e:
        return jsonify({'error': f'An error occurred: {str(e)}'}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)