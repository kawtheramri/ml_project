"""
deploiement_prefect.py
Planifie le lancement automatique des flows du pipeline ML avec Prefect.

Terminal 1 : prefect server start
Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
             python deploiement_prefect.py
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
"""
import glob
import os
import shutil

from prefect import flow, serve, task

from pipeline_prefect import all_flow, code_flow, evaluate_flow, install_flow, train_flow


@task(name="Nettoyage des fichiers temporaires")
def clean_files():
    """Supprime les caches Python et pytest."""
    for folder in glob.glob("**/__pycache__", recursive=True) + [".pytest_cache"]:
        if os.path.isdir(folder) and "venv" not in folder:
            shutil.rmtree(folder)
            print(f"Supprimé : {folder}")


@flow(name="clean")
def clean_flow():
    """Maintenance : nettoyage du projet."""
    clean_files()


if __name__ == "__main__":
    serve(
        # Pipeline complet : planifié une fois par jour à 02h00
        all_flow.to_deployment(
            name="ml-pipeline-all", cron="0 2 * * *", tags=["mlops", "full-pipeline"]
        ),
        # Les autres flows : lancement manuel depuis le Terminal 3
        install_flow.to_deployment(name="ml-pipeline-install", tags=["mlops", "setup"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops", "code-quality"]),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]),
        clean_flow.to_deployment(name="ml-pipeline-clean", tags=["mlops", "maintenance"]),
    )
