
import numpy as np

from sklearn.ensemble import RandomForestRegressor


def test_model_training():

    # Sample training data
    X = np.array([
        [1000, 2],
        [1500, 3],
        [2000, 3],
        [2500, 4],
        [3000, 4]
    ])

    y = np.array([
        2000000,
        3000000,
        4000000,
        5000000,
        6000000
    ])

    # Create model
    model = RandomForestRegressor(
        n_estimators=10,
        random_state=42
    )

    # Train model
    model.fit(X, y)

    # Generate prediction
    prediction = model.predict([[1800, 3]])

    # Check prediction shape
    assert prediction.shape == (1,)

    # Check prediction is valid
    assert np.isfinite(prediction[0])

    # Check prediction is positive
    assert prediction[0] > 0
