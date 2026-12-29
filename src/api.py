
import mlflow.pyfunc

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Load the approved model once when the app starts
model = mlflow.pyfunc.load_model(
    "models:/house-price-model@champion"
)


class HouseInput(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    age: float


@app.get("/")
def home():
    return {"message": "House Price Prediction API"}


@app.post("/predict")
def predict(data: HouseInput):

    # Prepare input in the same feature order as training
    input_data = [[
        data.area,
        data.bedrooms,
        data.bathrooms,
        data.age
    ]]

    prediction = model.predict(input_data)

    return {
        "predicted_price": float(prediction[0])
    }
