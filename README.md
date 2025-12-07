# Segmentation Starter (PyTorch + SMP + MLflow)

**But** : entraîner rapidement un modèle de segmentation (U-Net/DeepLab/FPN) sur un **serveur GPU distant** (RunPod/AWS/Lambda/Vertex) via **VS Code Remote - SSH**, tout en **trackant sur un MLflow local**.

## 1) Structure
```text
segmentation_repo/
├─ src/
│  ├─ dataset.py
│  ├─ model.py
│  ├─ train_core.py
│  ├─ train_cli.py
│  ├─ metrics.py
│  └─ utils.py
├─ notebooks/01_train_segmentation.ipynb
├─ configs/
│  ├─ mlflow_config.yaml
│  └─ train_config.yaml
├─ requirements.txt
├─ environment.yml
├─ Makefile
├─ MLproject
└─ README.md
```

## 2) Pré-requis (local)
- Python 3.10+
- MLflow UI local :
  ```bash
  mlflow ui --port 5000
  ```

## 3) Tunnel SSH inverse (pour pointer les runs distants vers MLflow local)
Sur ta machine **locale** :
```bash
ssh -R 5000:localhost:5000 USER@IP_DU_SERVEUR
```
Dans le **code sur le serveur** :
```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
```

## 4) Installation (sur le serveur GPU, via VS Code Remote - SSH)
```bash
# 1) Créer un venv
python -m venv .venv && source .venv/bin/activate

# 2) Installer PyTorch GPU (exemple CUDA 12.x ; adapte depuis pytorch.org)
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3) Dépendances projet
pip install -r requirements.txt
```

## 5) Lancer un entraînement (depuis le serveur)
- Édite `configs/train_config.yaml`
- Puis :
  ```bash
  make train
  ```
  ou
  ```bash
  python -m src.train_cli --config configs/train_config.yaml
  ```

## 6) Voir les résultats
- Ouvre `http://localhost:5000` sur **ta machine locale**
- Tous les runs apparaissent (params, métriques, artefacts).

## 7) Pousser sur GitHub (depuis ta machine locale)
```bash
git init
git add .
git commit -m "init: segmentation starter"
# Via GitHub CLI :
# gh repo create seg-starter --private --source=. --remote=origin --push
# OU : via GitHub web → créer repo puis :
git branch -M main
git remote add origin https://github.com/<user>/seg-starter.git
git push -u origin main
```

## 8) Notes
- `MLproject` permet d'exécuter avec `mlflow run .`.
- `Makefile` ajoute des raccourcis pratiques.
- `environment.yml` disponible si tu préfères Conda/Mamba.
