# ML System with FastAPI, Docker, MLflow and Streamlit

Проект представляет собой полный ML-пайплайн: обучение модели классификации ирисов, развёртывание в виде REST API, контейнеризация, отслеживание экспериментов (MLflow) и веб-интерфейс для пользователя (Streamlit).

## Структура проекта

```
ml-fastapi-docker/
│
├── train.py              # Обучение модели + MLflow logging + регистрация в Model Registry
├── main.py               # FastAPI приложение (эндпоинты / и /predict)
├── app_frontend.py       # Streamlit фронтенд
├── model.joblib          # Сохранённая модель (создаётся после train.py)
├── requirements.txt      # Зависимости Python
├── Dockerfile            # Инструкция для сборки Docker-образа
└── README.md             # Этот файл
```

## Запуск (локально)

### 1. Клонировать/создать папку и перейти в неё

```bash
mkdir ml-fastapi-docker
cd ml-fastapi-docker
```

### 2. Создать виртуальное окружение

```bash
python -m venv venv
```

Активировать:

- **Windows**: `venv\Scripts\activate`
- **Mac/Linux**: `source venv/bin/activate`

### 3. Установить зависимости

```bash
pip install -r requirements.txt
```

Содержимое `requirements.txt`:

```
fastapi
uvicorn
scikit-learn
joblib
numpy
streamlit
mlflow
pandas
```

### 4. Обучить модель и сохранить (с MLflow)

```bash
python train.py
```

После выполнения:

- появится файл `model.joblib`
- в MLflow появится эксперимент `Iris_Experiment` с параметрами, метриками и моделью
- модель будет зарегистрирована в Model Registry с именем `IrisClassifier`

Посмотреть MLflow UI:

```bash
mlflow ui
```

Затем открыть `http://localhost:5000`

### 5. Запустить FastAPI (локально)

```bash
uvicorn main:app --reload --port 8000
```

Проверить:

- Корневой эндпоинт: `http://localhost:8000` → `{"message":"ML API is running"}`
- Документация Swagger: `http://localhost:8000/docs` (можно тестировать POST /predict)

### 6. Запустить Streamlit фронтенд (в другом терминале)

```bash
streamlit run app_frontend.py
```

Откроется браузер с UI. Введи параметры цветка и получи предсказание.

**Важно:** Streamlit обращается к API по адресу `http://localhost:8000/predict`. FastAPI должен быть запущен.

## Запуск через Docker (контейнеризация)

### 1. Собрать образ

```bash
docker build -t ml-fastapi-app .
```

### 2. Запустить контейнер

```bash
docker run -p 8000:8000 ml-fastapi-app
```

### 3. Проверить

- `http://localhost:8000`
- `http://localhost:8000/docs`

Streamlit отдельно в Docker в этом примере не собран, но при желании можно добавить `docker-compose.yml`.


## Пример запроса к API (через curl)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

Ответ:

```json
{
  "prediction": 0,
  "class_name": "setosa"
}
```
