"""main.py — Exécution du pipeline via arguments CLI.

Exemples :
  python main.py --prepare
  python main.py --train
  python main.py --evaluate
  python main.py --all
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    p = argparse.ArgumentParser(description="Pipeline ML - Churn")
    p.add_argument("--data", default="Churn_Modelling.csv")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--prepare", action="store_true", help="Préparer les données")
    p.add_argument("--train", action="store_true", help="Entraîner + sauvegarder")
    p.add_argument("--evaluate", action="store_true", help="Charger + évaluer")
    p.add_argument("--all", action="store_true", help="Tout le pipeline")
    a = p.parse_args()

    if not any([a.prepare, a.train, a.evaluate, a.all]):
        p.print_help()
        return

    X_train, X_test, y_train, y_test, scaler = prepare_data(a.data)
    if a.prepare:
        print(f"Données prêtes : train={X_train.shape}, test={X_test.shape}")
    if a.train or a.all:
        model = train_model(X_train, y_train)
        save_model(model, scaler, a.model)
    if a.evaluate or a.all:
        model, _ = load_model(a.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
