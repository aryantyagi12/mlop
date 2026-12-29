import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient

from src.train_mlflow import train_with_mlflow


def test_train_with_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)

    rows = [
        {"area": 800 + i * 150, "bedrooms": 2 + (i % 3), "bathrooms": 1 + (i % 2), "age": 1 + i, "price": 40.0 + i * 8.5}
        for i in range(15)
    ]
    pd.DataFrame(rows).to_csv(raw_dir / "house_price_training_data.csv", index=False)

    prev_uri = mlflow.get_tracking_uri()
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    try:
        train_with_mlflow(tracking_uri=tracking_uri)

        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name("house-price-prediction")
        assert experiment is not None

        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        assert len(runs) == 3

        best_run = min(runs, key=lambda r: r.data.metrics["rmse"])
        champion_version = client.get_model_version_by_alias("house-price-model", "champion")
        assert champion_version.run_id == best_run.info.run_id

        loaded_model = mlflow.pyfunc.load_model("models:/house-price-model@champion")
        sample = pd.DataFrame(
            [{"area": 1500, "bedrooms": 3, "bathrooms": 2, "age": 5}]
        )
        preds = loaded_model.predict(sample)
        assert len(preds) == 1
        assert preds[0] > 0
    finally:
        mlflow.set_tracking_uri(prev_uri)
