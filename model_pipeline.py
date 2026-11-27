"""model_pipeline.py — Fonctions modulaires du pipeline ML (Churn Modelling)."""

# ===== a. Imports =====
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

TARGET = "Exited"
DROP_COLS = ["RowNumber", "CustomerId", "Surname", "Geography"]


# ===== b. Fonctions =====
def prepare_data(path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, nettoie, encode et découpe en train/test.

    Retourne : X_train, X_test, y_train, y_test, scaler
    """
    df = pd.read_csv(path)
    df = df.drop_duplicates().dropna()
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=DROP_COLS)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # fit sur le train UNIQUEMENT, transform sur le test
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Affiche et retourne accuracy, matrice de confusion et rapport."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Accuracy : {acc * 100:.2f}%")
    print("Matrice de confusion :\n", cm)
    print(classification_report(y_test, y_pred))
    return {"accuracy": acc, "confusion_matrix": cm}


def save_model(model, scaler=None, path="model.joblib"):
    """Sauvegarde le modèle (et le scaler) avec joblib."""
    joblib.dump({"model": model, "scaler": scaler}, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé. Retourne (model, scaler)."""
    obj = joblib.load(path)
    return obj["model"], obj["scaler"]
