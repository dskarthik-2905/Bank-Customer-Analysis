import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from pathlib import Path
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

def get_validated_input(prompt, validation_type, options=None):
    """A robust function to get and validate user input."""
    while True:
        user_input = input(prompt).strip()
        try:
            if validation_type == 'int': return int(user_input)
            if validation_type == 'float': return float(user_input)
            if validation_type == 'choice':
                user_input_formatted = user_input.title()
                if user_input_formatted in options: return user_input_formatted
                else: print(f"Invalid input. Please choose from: {', '.join(options)}")
            elif validation_type == 'yesno':
                if user_input.lower() in ['y', 'yes']: return True
                if user_input.lower() in ['n', 'no']: return False
                else: print("Invalid input. Please enter 'y' or 'n'.")
        except ValueError:
            print("Invalid input. Please enter a valid number.")

def train_model():
    """Loads data, preprocesses it, and trains the tuned ensemble model."""
    print("--- Training The Tuned Super-Model ---")
    try:
        script_dir = Path(__file__).parent
        file_path = script_dir / 'dataset' / 'train.csv'
        df = pd.read_csv(file_path)
        print("The Dataset loaded successfully!")
    except Exception as e:
        print(f"CRITICAL ERROR: Could not find or read 'dataset/train.csv'. Details: {e}")
        return None, None, None

    feature_columns = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
    X = df[feature_columns]
    y = df['Exited']

    categorical_features = ['Geography', 'Gender']
    numerical_features = [col for col in feature_columns if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ], remainder='passthrough')

    preprocessor.fit(X)
    X_processed = preprocessor.transform(X)

    churn_weight = (y == 0).sum() / (y == 1).sum()

    rf_clf = RandomForestClassifier(
        n_estimators=200,         
        max_depth=12,             
        class_weight='balanced',  
        random_state=42
    )

    xgb_clf = XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        scale_pos_weight=churn_weight, 
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    )

    ensemble_model = VotingClassifier(
        estimators=[('rf', rf_clf), ('xgb', xgb_clf)],
        voting='soft'
    )

    ensemble_model.fit(X_processed, y)
    print("Model Trained Successfully")
    return ensemble_model, preprocessor, feature_columns

def predict_new_customer(model, preprocessor, feature_columns):
    """Gathers user input and uses the ensemble model for prediction."""
    print("\n---Enter Customer Details---")
    
    new_customer = {
        'CreditScore': get_validated_input("Enter Credit Score (e.g., 650): ", 'int'),
        'Geography': get_validated_input("Enter Geography (France, Germany, Spain): ", 'choice', options=['France', 'Germany', 'Spain']),
        'Gender': get_validated_input("Enter Gender (Male, Female): ", 'choice', options=['Male', 'Female']),
        'Age': get_validated_input("Enter Age (e.g., 40): ", 'int'),
        'Tenure': get_validated_input("Enter Tenure in years (e.g., 3): ", 'int'),
        'Balance': get_validated_input("Enter Account Balance (e.g., 60000): ", 'float'),
        'NumOfProducts': get_validated_input("Enter Number of Products (e.g., 2): ", 'int'),
        'HasCrCard': 1 if get_validated_input("Does the customer have a Credit Card? (y/n): ", 'yesno') else 0,
        'IsActiveMember': 1 if get_validated_input("Is the customer an Active Member? (y/n): ", 'yesno') else 0,
        'EstimatedSalary': get_validated_input("Enter Estimated Salary (e.g., 50000): ", 'float')
    }

    new_customer_df = pd.DataFrame([new_customer])[feature_columns]
    new_customer_processed = preprocessor.transform(new_customer_df)
    
    prediction = model.predict(new_customer_processed)
    prediction_proba = model.predict_proba(new_customer_processed)

    print("\n-------------------- FINAL PREDICTION --------------------")
    if prediction[0] == 1:
        churn_probability = prediction_proba[0][1] * 100
        print(f"Result: This customer is likely to CHURN (Confidence: {churn_probability:.2f}%)")
    else:
        stay_probability = prediction_proba[0][0] * 100
        print(f"Result: This customer is likely to STAY (Confidence: {stay_probability:.2f}%)")
    print("----------------------------------------------------------")

def main():
    """Main function to run the application."""
    model, preprocessor, feature_columns = train_model()
    
    if model:
        while True:
            predict_new_customer(model, preprocessor, feature_columns)
            if not get_validated_input("\nDo you want to predict another customer? (y/n): ", 'yesno'):
                break
    
    print("\nExiting application. Goodbye!")

if __name__ == "__main__":
    main()