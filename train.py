import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train(path):
    data = pd.read_csv(path)
    if "target" not in data:
        raise ValueError("CSV must contain a target column")
    data = data.dropna(subset=["target"]).drop_duplicates()
    y = data.pop("target")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both binary labels 0 and 1")
    X = data.apply(pd.to_numeric, errors="raise")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": SVC()
    }
    for name, estimator in models.items():
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        print(f"\n{name}: accuracy={accuracy_score(y_test, predictions):.3f}")
        print(classification_report(y_test, predictions, zero_division=0))
        print(confusion_matrix(y_test, predictions))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    train(parser.parse_args().csv)
