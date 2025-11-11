from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from engine import MyLinearRegression # We still need the blueprint
import pickle # The "loading" tool

# 1. Initialize the App
app = FastAPI()

# 2. Load the "Pre-Forged" model from disk
print("--- LOADING FORGED MODEL ---")
with open('model.pkl', 'rb') as f:
    # 'rb' means "read binary"
    model = pickle.load(f)
print("Model loaded and ready to serve!")

# 3. Define the Data Structure ("Menu")
class HouseData(BaseModel):
    house_size: float

# 4. Define Routes (Endpoints)

@app.get("/")
def home():
    return {"message": "MLOps API is running!"}

@app.post("/predict")
def predict_price(data: HouseData):
    # This part is unchanged!
    size = data.house_size
    prediction = model.predict(np.array([size]))
    return {
        "input_size": size,
        "predicted_price": round(float(prediction[0]), 2)
    }