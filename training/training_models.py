import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

def main():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # v1: simple + fast baseline
    v1 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000))
    ])
    v1.fit(X_train, y_train)
    v1_proba = v1.predict_proba(X_test)[:, 1]
    print("v1 ROC-AUC:", roc_auc_score(y_test, v1_proba))

    # v2: “improved” model
    v2 = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1, max_depth=None
    )
    v2.fit(X_train, y_train)
    v2_proba = v2.predict_proba(X_test)[:, 1]
    print("v2 ROC-AUC:", roc_auc_score(y_test, v2_proba))

    joblib.dump(v1, "services/model_api_v1/model.joblib")
    joblib.dump(v2, "services/model_api_v2/model.joblib")
    print("Saved model artifacts into services/model_api_v1 and model_api_v2")

if __name__ == "__main__":
    main()