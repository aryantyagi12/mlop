import pandas as pd
import pytest

from src.validate_data import validate_dataset


def _write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_validate_dataset_valid(tmp_path):
    csv_path = tmp_path / "valid.csv"
    _write_csv(
        csv_path,
        [{"area": 1200, "bedrooms": 3, "bathrooms": 2, "age": 5, "price": 50.0}],
    )
    validate_dataset(csv_path)


def test_validate_dataset_missing_column(tmp_path):
    csv_path = tmp_path / "missing_col.csv"
    _write_csv(csv_path, [{"area": 1200, "bedrooms": 3, "age": 5, "price": 50.0}])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataset(csv_path)


def test_validate_dataset_missing_values(tmp_path):
    csv_path = tmp_path / "nulls.csv"
    _write_csv(
        csv_path,
        [{"area": None, "bedrooms": 3, "bathrooms": 2, "age": 5, "price": 50.0}],
    )
    with pytest.raises(ValueError, match="missing values"):
        validate_dataset(csv_path)


def test_validate_dataset_invalid_values(tmp_path):
    csv_path = tmp_path / "negative.csv"
    _write_csv(
        csv_path,
        [{"area": 1200, "bedrooms": 3, "bathrooms": 2, "age": -1, "price": 50.0}],
    )
    with pytest.raises(ValueError, match="Age cannot be negative"):
        validate_dataset(csv_path)
