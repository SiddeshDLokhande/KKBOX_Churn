import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss, classification_report
import joblib
import shap
import os


def train_and_evaluate():
    print("Loading and processing data...")
    df = pd.read_csv(os.path.join("./data", "processed_features.csv"))

    X = df.drop(columns=["msno", "is_churn"])
    y = df["is_churn"]

    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training XGBoost model with cost-sensitive approach...")
    # calculating scale_pos_weight to handle class imbalance
    scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )

    # model.fit(X_train,y_train,early_stopping_rounds=10,eval_set=[(X_test,y_test)],verbose=False)
    model.fit(X_train, y_train)

    print("Evaluating model performance...")
    preds = model.predict(X_test)
    pred_probs = model.predict_proba(X_test)[:, 1]
    print(f"ROC_AUC_Score: {roc_auc_score(y_test,pred_probs):.4f}")
    print(f"Log_Loss: {log_loss(y_test,pred_probs):.4f}")
    print(classification_report(y_test, preds))

    return model,X_train

if __name__ == "__main__":
    os.makedirs("./models", exist_ok=True)

    trained_model, X_train = train_and_evaluate()

    print("Calculating SHAP values for model interpretability...")
    explainer = shap.TreeExplainer(trained_model)
    # print(explainer.expected_value)

    print("Saving the trained model,Serializing assets...")
    joblib.dump(trained_model, "./models/xgb_churn_model.pkl")
    joblib.dump(explainer, "./models/shap_explainer.pkl")

    #small amount of data for reference
    X_train.sample(1000).to_csv("./data/reference_data.csv", index=False)
    print("Model training and evaluation complete. Artifacts saved to ./models/")

