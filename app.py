import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("age_gender_model.h5")
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

age_labels = ["0-10", "11-20", "21-30", "31-40", "41-50", "50+"]

st.title("👤 Age & Gender Detection App")

uploaded_file = st.file_uploader("Upload Image")

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Image not loaded properly")
        st.stop()

    st.image(img, caption="Uploaded Image", channels="BGR")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    st.write("Faces detected:", len(faces))

    if len(faces) == 0:
        st.error("No face detected — try a clearer front face image")
        st.stop()

    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]

        if face.size == 0:
            continue

        face = cv2.resize(face, (64, 64))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)

        age_pred, gender_pred = model.predict(face, verbose=0)

        # ---------------- AGE ----------------
        age_index = np.argmax(age_pred)
        age = age_labels[age_index]
        age_conf = float(age_pred[0][age_index])

        age_text = f"Age: {age} ({age_conf:.2f} confidence)"

        # ---------------- GENDER ----------------
        gender_prob = float(gender_pred[0][0])
        gender = "Female" if gender_prob > 0.5 else "Male"

        # FINAL LABEL
        label = f"{gender}, {age}"

        # CLEAN OUTPUT UI
        st.success(age_text)
        st.success(f"Gender: {gender}")

        # DRAW BOX
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    st.image(img, channels="BGR")