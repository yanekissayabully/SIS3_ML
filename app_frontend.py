import streamlit as st
import requests
import json

st.set_page_config(page_title="Iris Classifier")
st.title("Предсказание вида ириса")

st.markdown("Введите параметры цветка:")

sepal_length = st.slider("Длина чашелистика (cm)", 4.0, 8.0, 5.1)
sepal_width = st.slider("Ширина чашелистика (cm)", 2.0, 4.5, 3.5)
petal_length = st.slider("Длина лепестка (cm)", 1.0, 7.0, 1.4)
petal_width = st.slider("Ширина лепестка (cm)", 0.1, 2.5, 0.2)

#Кнопка
if st.button("Определить вид"):
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }

    try:
        #Здесь API может быть локально либо в докере
        response = requests.post("http://localhost:8000/predict", json=payload)
        if response.status_code == 200:
            result = response.json()
            st.success(f"Предсказанный класс: **{result['class_name']}** (код {result['prediction']})")
        else:
            st.error("Ошибка API")
    except:
        st.error("Не удалось соединиться с API")