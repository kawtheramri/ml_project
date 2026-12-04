"""
pipeline_prefect.py
Orchestration du pipeline ML (Churn bancaire) avec Prefect.
"""

import argparse
import subprocess
import sys

from prefect import flow, task

# Fonctions du pipeline appelées via main.py
from main import prepare_data, train_model, save_model, load_model, evaluate_model

# Seuls les fichiers du projet sont analysés (qualité / sécurité)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(command):
    """Exécute une commande et affiche sa sortie."""
    print("$", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode


# ======================================================
# TASKS : dépendances et code
# ======================================================


@task(name="Récupération du projet")
def pull_project():
    """0) Récupérer la dernière version du projet depuis le dépôt Git."""
    if run_command(["git", "pull", "origin", "main"]) != 0:
        raise RuntimeError("Échec de la récupération du projet (git pull)")


@task(name="Installer les dépendances")
def install_dependencies():
    """Installer les bibliothèques de requirements.txt."""
    if (
        run_command(
            [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
        )
        != 0
    ):
        raise RuntimeError("Échec de l'installation des dépendances")


@task(name="Formatage du code")
def format_code():
    """1. Formater le code avec black."""
    run_command([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualité du code")
def check_quality():
    """2. Analyser la qualité du code avec pylint."""
    run_command(
        [sys.executable, "-m", "pylint", "--disable=C0114,C0116,C0103", *PROJECT_FILES]
    )


@task(name="Sécurité du code")
def check_security():
    """3. Analyser la sécurité du code avec bandit."""
    run_command([sys.executable, "-m", "bandit", "-ll", *PROJECT_FILES])


@task(name="Tests unitaires")
def run_tests():
    """4. Exécuter les tests unitaires avec pytest."""
    if run_command([sys.executable, "-m", "pytest", "-q", "tests"]) != 0:
        raise RuntimeError("Des tests unitaires ont échoué")


# ======================================================
# TASKS : données et modèle
# ======================================================


@task(name="Préparation des données")
def prepare_task():
    """Charger et prétraiter les données."""
    return prepare_data()


@task(name="Entraînement du modèle")
def train_task(X_train, y_train):
    """Entraîner le modèle."""
    return train_model(X_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model, scaler):
    """Sauvegarder le modèle et le scaler."""
    save_model(model, scaler)


@task(name="Chargement du modèle")
def load_task():
    """Charger le modèle et le scaler."""
    return load_model()


@task(name="Évaluation du modèle")
def evaluate_task(model, X_test, y_test):
    """Évaluer le modèle."""
    return evaluate_model(model, X_test, y_test)


# ======================================================
# FLOWS
# ======================================================


@flow(name="install")
def install_flow():
    """Installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="all")
def all_flow():
    """Dépendances -> code -> préparation -> entraînement -> sauvegarde -> évaluation."""
    pull_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    X_train, X_test, y_train, y_test, scaler = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model, scaler)
    return evaluate_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    """Préparation des données + entraînement du modèle."""
    X_train, _, y_train, _, scaler = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model, scaler)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle + évaluation."""
    _, X_test, _, y_test, _ = prepare_task()
    model, _ = load_task()
    return evaluate_task(model, X_test, y_test)


# ======================================================
# SCRIPT DE LANCEMENT
# ======================================================


@flow(name="git")
def git_flow():
    """Récupération du projet depuis le dépôt distant."""
    pull_project()


@task(name="Lancement de l'API FastAPI")
def run_api():
    """Démarre l'API FastAPI avec uvicorn sur le port 8000."""
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app:app", "--reload",
         "--host", "0.0.0.0", "--port", "8000"],
        check=True,
    )


@flow(name="api")
def api_flow():
    """Lancement de l'API de prédiction."""
    run_api()


FLOWS = {
    "api": api_flow,
    "git": git_flow,
    "all": all_flow,
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré avec Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
