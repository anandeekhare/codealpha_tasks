from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = Path(__file__).parent / "data" / "customers.csv"

def main():
    data = pd.read_csv(DATA_PATH)
    features = ["tenure_months", "monthly_charges", "support_calls"]
    X = data[features]
    y = data["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("CUSTOMER CHURN PREDICTION")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    sample = pd.DataFrame([{
        "tenure_months": 4,
        "monthly_charges": 85,
        "support_calls": 3
    }])
    result = model.predict(sample)[0]
    print("Sample customer prediction:", "Likely to churn" if result == 1 else "Unlikely to churn")

if __name__ == "__main__":
    main()
