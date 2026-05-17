import streamlit as st
import requests
import base64
from PIL import Image
import io

API_URL = "http://111.88.154.212:8000"

st.title("🐱🐶 Детекция кошек и собак")

uploaded_files = st.file_uploader(
    "Загрузите одно или несколько изображений",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("Найти котиков и собачек"):
        for file in uploaded_files:
            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.image(file, caption=file.name, width=300)
            with col2:
                with st.spinner(f"Обрабатывается {file.name}..."):
                    files = {"file": (file.name, file.getvalue(), file.type)}
                    resp = requests.post(f"{API_URL}/predict_image", files=files)
                    if resp.status_code == 200:
                        data = resp.json()
                        img_bytes = base64.b64decode(data["image_base64"])
                        st.image(Image.open(io.BytesIO(img_bytes)), caption="Результат", width=300)
                        if data["objects"]:
                            st.write("**Найденные объекты:**")
                            for obj in data["objects"]:
                                st.write(f"- {obj['class_name']} (уверенность: {obj['score']})")
                        else:
                            st.info("Объекты не найдены.")
                    else:
                        st.error(f"Ошибка обработки {file.name}")
