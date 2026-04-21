from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="ML API SIS3", description="Iris classifier API", version="666")

#Загружаем модель при старте
try:
    model = joblib.load("model.joblib")
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")
    model = None

#Схема входных данных
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

#Корневой эндпоинт
@app.get("/")
def root():
    return {"message": "ML API is running"}

#Эндпоинт предсказания
@app.post("/predict")
def predict(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    #Преобразуем вход в нампай массив
    input_array = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])

    prediction = model.predict(input_array)
    predicted_class = int(prediction[0])

    return {
        "prediction": predicted_class,
        "class_name": ["setosa", "versicolor", "virginica"][predicted_class]
    }