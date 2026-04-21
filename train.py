import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import mlflow
import mlflow.sklearn

# Загружаем данные
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

#Делим на трейн и тест 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Параметры модели
n_estimators = 100
max_depth = 3

#Обучаем
model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
model.fit(X_train, y_train)

#Оценка
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy: {acc:.2f}")
print(f"F1-score: {f1:.2f}")

#Сохраняем модель локально
joblib.dump(model, "model.joblib")

#MLflow: логируем параметры, метрики, модель
mlflow.set_experiment("Iris_Experiment")
with mlflow.start_run():
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    #Логируем саму модель в MLflow
    mlflow.sklearn.log_model(model, "model")

    #Регистрируем в Model Registry
    mlflow.register_model(f"runs:/{mlflow.active_run().info.run_id}/model", "IrisClassifier")

print("Модель обучена и сохранена")
print("MLflow эксперимент записан")