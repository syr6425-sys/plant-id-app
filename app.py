import streamlit as st, numpy as np, tensorflow as tf
from PIL import Image
st.title("Korean Plant Identifier")
model = st.cache_resource(lambda: tf.keras.models.load_model("model.keras"))()
classes = open("classes.txt").read().splitlines()
img = st.file_uploader("Upload a plant photo", type=["jpg", "jpeg", "png"]) or st.camera_input("Or take a photo")
if img is None: st.stop()
pil = Image.open(img).convert("RGB")
_ = st.image(pil, width=300)
p = model.predict(np.array(pil.resize((224, 224)))[None].astype("float32"), verbose=0)[0]
t = p.argsort()[-3:][::-1]
_ = st.warning("Not sure (low confidence)") if p[t[0]] < 0.5 else None
_ = [st.write(f"{classes[i]}: {p[i]*100:.1f}%") for i in t]
