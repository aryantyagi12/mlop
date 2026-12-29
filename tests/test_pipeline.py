import json

import joblib
import pandas as pd

from src.prepare import prepare_data
from src.train import train_model


def test_prepare_and_train_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)

    rows = [
        {"area": 1000 + i * 150, "bedrooms": 2 + (i % 3), "age": 1 + i, "price": 2500000 + i * 350000}
        for i in range(10)
    ]
    rows.append({"area": None, "bedrooms": 2, "age": 6, "price": 2100000})
    df = pd.DataFrame(rows)
    df.to_csv(raw_dir / "houses.csv", index=False)

    prepare_data()

    processed_path = tmp_path / "data" / "processed" / "houses.csv"
    assert processed_path.exists()
    processed_df = pd.read_csv(processed_path)
    assert len(processed_df) == 10
    assert not processed_df.isna().any().any()

    train_model()

    model_path = tmp_path / "models" / "house_price.joblib"
    metrics_path = tmp_path / "metrics.json"
    assert model_path.exists()
    assert metrics_path.exists()

    model = joblib.load(model_path)
    pred = model.predict(pd.DataFrame([[1600, 3, 3]], columns=["area", "bedrooms", "age"]))
    assert pred.shape == (1,)
    assert pred[0] > 0

    metrics = json.loads(metrics_path.read_text())
    assert set(metrics.keys()) == {"rmse", "r2_score"}
    assert metrics["rmse"] >= 0
