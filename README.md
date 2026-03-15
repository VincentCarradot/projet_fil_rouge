# Projet Fil Rouge - MLOps Predictive Maintenance (NASA C-MAPSS FD001)

Ce projet met en place une chaine MLOps complete pour predire la **RUL** (Remaining Useful Life) de moteurs turbofan a partir du dataset NASA C-MAPSS (subset FD001).

Le repo couvre:
- preparation des donnees (download, ingestion, feature engineering),
- entrainement et benchmark de modeles,
- suivi MLflow (tracking + model registry + artifacts MinIO),
- serving FastAPI,
- monitoring Prometheus + Grafana,
- manifests Kubernetes (overlay `dev`).

## Stack technique

- Python (training + API)
- MLflow 2.16 (tracking/registry)
- PostgreSQL (backend store MLflow)
- MinIO (artifacts S3)
- FastAPI + Uvicorn (inference)
- Prometheus + Grafana (monitoring)
- Docker Compose (orchestration locale)

## Arborescence utile

```text
.
|- data/
|  |- raw/                 # fichiers FD001
|  |- features/            # parquet, scaler, benchmark, sequences
|- src/
|  |- data/                # ingestion + feature engineering
|  |- models/              # modeles ML
|  |- training/            # train.py / benchmark.py
|  |- serving/             # API FastAPI + Dockerfile
|  |- monitoring/          # drift detector
|- monitoring/prometheus/  # config Prometheus
|- k8s/                    # manifests kustomize
|- docker-compose.yml
|- Makefile
|- .env.example
```

## Prerequis

- Docker Desktop (ou Docker Engine + Compose v2)
- Make (optionnel mais pratique)
- Python 3.11+ (si execution locale hors Docker)

## 1) Lancer toute la stack (recommande)

1. Copier la conf d'environnement:

```bash
cp .env.example .env
```

2. Demarrer les services:

```bash
make docker-up
```

ou sans `make`:

```bash
docker compose up -d
```

3. Verifier les interfaces:

- MLflow: http://localhost:5000
- API docs: http://localhost:8000/docs
- API health: http://localhost:8000/health
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (login `admin` / `admin`)
- MinIO console: http://localhost:9001

4. Arreter la stack:

```bash
make docker-down
```

ou:

```bash
docker compose down -v
```

## 2) Workflow data + training (local Python)

> Utile pour regenerer les features et entrainer de nouveaux modeles.

1. Installer les dependances:

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

2. Telecharger et preparer FD001:

```bash
make data
```

Equivalent:

```bash
python data/download_data.py
python -m src.data.ingestion
python -m src.data.features
```

3. Entrainer un modele (XGBoost par defaut):

```bash
make train
```

Equivalent:

```bash
python -m src.training.train --model xgboost
```

4. Lancer un benchmark multi-modeles:

```bash
make benchmark
```

Le resultat est ecrit dans:
- `data/features/benchmark_results.csv`

## 3) Lancer l'API en local (hors Docker)

```bash
make serve
```

Equivalent:

```bash
cd src/serving
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## 4) Exemple d'appel API

Endpoint:
- `POST /predict`

Exemple:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "unit_id": 1,
    "cycle": 100,
    "setting_1": 0.0,
    "setting_2": 0.0,
    "setting_3": 100.0,
    "sensor_2": 641.82,
    "sensor_3": 1589.70,
    "sensor_4": 1400.60,
    "sensor_7": 554.36,
    "sensor_8": 2388.06,
    "sensor_9": 9046.19,
    "sensor_11": 47.47,
    "sensor_12": 521.66,
    "sensor_13": 2388.02,
    "sensor_14": 8138.62,
    "sensor_15": 8.4195,
    "sensor_17": 391,
    "sensor_20": 39.06,
    "sensor_21": 23.4190
  }'
```

## 5) Commandes utiles

```bash
make help        # liste des cibles
make test        # tests pytest
make docker-up   # start stack docker
make docker-down # stop + suppression volumes
make k8s-deploy  # deploy kustomize dev
make k8s-delete  # nettoyage k8s
```

