import importlib
import sys
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError


def _load_api_with_mock_model(monkeypatch, return_value=4200000.0):
    fake_model = MagicMock()
    fake_model.predict.return_value = [return_value]
    mock_load = MagicMock(return_value=fake_model)

    import mlflow.pyfunc

    monkeypatch.setattr(mlflow.pyfunc, "load_model", mock_load)
    sys.modules.pop("src.api", None)
    api = importlib.import_module("src.api")
    return api, fake_model, mock_load


def test_api_home_and_routes(monkeypatch):
    api, _, mock_load = _load_api_with_mock_model(monkeypatch)

    mock_load.assert_called_once_with("models:/house-price-model@champion")
    assert api.home() == {"message": "House Price Prediction API"}

    route_paths = {route.path for route in api.app.routes}
    assert "/" in route_paths
    assert "/predict" in route_paths


def test_api_predict(monkeypatch):
    api, fake_model, _ = _load_api_with_mock_model(monkeypatch, return_value=5123456.75)

    payload = api.HouseInput(area=1800, bedrooms=4, bathrooms=3, age=2)
    response = api.predict(payload)

    fake_model.predict.assert_called_once_with([[1800.0, 4, 3, 2.0]])
    assert response == {"predicted_price": 5123456.75}


def test_api_input_validation(monkeypatch):
    api, _, _ = _load_api_with_mock_model(monkeypatch)

    with pytest.raises(ValidationError):
        api.HouseInput(area="not-a-number", bedrooms=3, bathrooms=2, age=5)
