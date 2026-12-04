"""
app.py
Exposition de la fonction predict() du modèle Churn via une API REST FastAPI.

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation :
    http://127.0.0.1:8000/docs
"""
import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")

# Colonnes dans l'ordre utilisé à l'entraînement
FEATURES = [
    "CreditScore", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]

app = FastAPI(
    title="API Prédiction Churn",
    description="Prédit si un client quitte la banque (1) ou reste (0).",
    version="1.0",
)


class Client(BaseModel):
    """Caractéristiques d'un client (corps JSON de POST /predict)."""
    CreditScore: float = Field(..., example=850)
    Gender: int = Field(..., example=0, description="0 = Female, 1 = Male")
    Age: float = Field(..., example=43)
    Tenure: int = Field(..., example=2)
    Balance: float = Field(..., example=125510.82)
    NumOfProducts: int = Field(..., example=1)
    HasCrCard: int = Field(..., example=1)
    IsActiveMember: int = Field(..., example=1)
    EstimatedSalary: float = Field(..., example=79084.10)


# Chargement du modèle entraîné depuis le disque (au démarrage de l'API)
try:
    model, scaler = load_model(MODEL_PATH)
except Exception as exc:  # pylint: disable=broad-except
    model, scaler = None, None
    print(f"Erreur de chargement du modèle ({MODEL_PATH}) : {exc}")


def predict(client: Client) -> int:
    """Normalise les données du client puis prédit avec le modèle."""
    data = pd.DataFrame([client.model_dump()])[FEATURES]
    data = pd.DataFrame(scaler.transform(data), columns=FEATURES)
    return int(model.predict(data)[0])


@app.get("/")
def home():
    """Vérifie que l'API fonctionne."""
    return {"message": "API Churn opérationnelle. Voir /docs", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(client: Client):
    """Prédit si le client quitte la banque."""
    if model is None:
        raise HTTPException(status_code=500, detail=f"Modèle introuvable : {MODEL_PATH}")
    try:
        result = predict(client)
    except Exception as exc:  # pylint: disable=broad-except
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {exc}") from exc
    return {
        "prediction": result,
        "resultat": "Le client quitte la banque (1)" if result == 1 else "Le client reste (0)",
    }


# ======================================================
# PERSPECTIVE : réentraînement du modèle via POST /retrain
# ======================================================
from model_pipeline import evaluate_model, prepare_data, save_model, train_model  # noqa: E402


class RetrainParams(BaseModel):
    """Hyperparamètres envoyés dans la requête POST /retrain."""
    n_estimators: int = Field(100, ge=10, le=1000, example=200,
                              description="Nombre d'arbres de la forêt aléatoire")
    test_size: float = Field(0.2, gt=0.05, lt=0.5, example=0.2,
                             description="Proportion des données de test")
    random_state: int = Field(42, example=42)


@app.post("/retrain")
def retrain_route(params: RetrainParams):
    """Réentraîne le modèle avec de nouveaux hyperparamètres, l'évalue et le sauvegarde."""
    global model, scaler  # pylint: disable=global-statement
    try:
        X_train, X_test, y_train, y_test, new_scaler = prepare_data(
            test_size=params.test_size, random_state=params.random_state)
        new_model = train_model(X_train, y_train,
                                n_estimators=params.n_estimators,
                                random_state=params.random_state)
        metrics = evaluate_model(new_model, X_test, y_test)
        save_model(new_model, new_scaler, MODEL_PATH)
    except Exception as exc:  # pylint: disable=broad-except
        raise HTTPException(status_code=500, detail=f"Erreur de réentraînement : {exc}") from exc

    # Le nouveau modèle remplace l'ancien sans redémarrer l'API
    model, scaler = new_model, new_scaler
    return {
        "message": "Modèle réentraîné et sauvegardé",
        "hyperparametres": params.model_dump(),
        "accuracy": round(float(metrics["accuracy"]), 4),
    }
