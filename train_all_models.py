# train_all_models.py

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from xgboost import XGBClassifier
from pathlib import Path
import joblib
import warnings

# Suppress harmless warnings for a cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

def train_and_save_all_models():
    """Trains and saves the Clustering, Regression, and Classification models."""
    print("--- 🚀 Starting Comprehensive Model Training ---")
    
    try:
        # This reliably finds the path to your script and data
        script_dir = Path(__file__).parent
        file_path = script_dir / 'dataset' / 'train.csv'
        df = pd.read_csv(file_path)
        print("✅ Dataset loaded successfully!")
    except Exception as e:
        print(f"❌ CRITICAL ERROR: Could not find 'dataset/train.csv'. Details: {e}")
        return

    # --- 1. CLUSTERING MODEL (K-Means) ---
    print("\n--- 1. Training Clustering Model ---")
    cluster_features = ['Age', 'Balance', 'NumOfProducts']
    X_cluster = df[cluster_features]
    kmeans_model = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans_model.fit(X_cluster)
    joblib.dump(kmeans_model, script_dir / 'kmeans_model.joblib')
    print("✅ K-Means Clustering model trained and saved.")

    # --- 2. REGRESSION MODEL (Linear Regression to predict Salary) ---
    print("\n--- 2. Training Regression Model ---")
    regression_features = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember']
    X_reg = df[regression_features]
    y_reg = df['EstimatedSalary']
    
    reg_cat_features = ['Geography', 'Gender']
    reg_num_features = [col for col in regression_features if col not in reg_cat_features]
    reg_preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), reg_num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), reg_cat_features)
    ])
    
    X_reg_processed = reg_preprocessor.fit_transform(X_reg)
    regression_model = LinearRegression()
    regression_model.fit(X_reg_processed, y_reg)
    joblib.dump(regression_model, script_dir / 'regression_model.joblib')
    joblib.dump(reg_preprocessor, script_dir / 'regression_preprocessor.joblib')
    print("✅ Linear Regression model and its preprocessor trained and saved.")
    
    # --- 3. CLASSIFICATION MODEL (Churn Prediction) ---
    print("\n--- 3. Training Classification Model ---")
    feature_columns = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
    X_class = df[feature_columns]
    y_class = df['Exited']

    class_cat_features = ['Geography', 'Gender']
    class_num_features = [col for col in feature_columns if col not in class_cat_features]
    class_preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), class_num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), class_cat_features)
    ])
    
    class_preprocessor.fit(X_class)
    X_class_processed = class_preprocessor.transform(X_class)

    churn_weight = (y_class == 0).sum() / (y_class == 1).sum()
    rf_clf = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced', random_state=42)
    xgb_clf = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, scale_pos_weight=churn_weight, use_label_encoder=False, eval_metric='logloss', random_state=42)
    
    ensemble_model = VotingClassifier(estimators=[('rf', rf_clf), ('xgb', xgb_clf)], voting='soft')
    ensemble_model.fit(X_class_processed, y_class)
    
    joblib.dump(ensemble_model, script_dir / 'churn_model.joblib')
    joblib.dump(class_preprocessor, script_dir / 'churn_preprocessor.joblib')
    print("✅ Churn Classification model and its preprocessor trained and saved.")
    print("\n--- ✅ All models are trained and ready. You can now run 'app.py' ---")

if __name__ == "__main__":
    train_and_save_all_models()