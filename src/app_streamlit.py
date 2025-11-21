# app_streamlit.py
# Streamlit UI for Multimodal RAG System

import streamlit as st
import os
from retrieve_generate import generate_answer
from PIL import Image
import tempfile

st.set_page_config(page_title="Multimodal RAG System", layout="wide")

st.title("📘 Multimodal Retrieval-Augmented Generation (RAG) System")
st.write("Enter a text query or upload an image to search the indexed PDF knowledge base.")

# Sidebar controls
st.sidebar.header("⚙️ Settings")
top_k = st.sidebar.slider("Top K Chunks to Retrieve", 1, 10, 5)

# User input
query = st.text_input("🔎 Enter your question:")
image_file = st.file_uploader("📤 Or upload an image for image-based search", type=["png", "jpg", "jpeg"])

if st.button("Run Search / Generate Answer"):
    if query:
        st.subheader("🔍 Performing Text-Based Search...")
        answer, retrieved = generate_answer(query, query_type="text", top_k=top_k)

    elif image_file:
        st.subheader("🖼️ Performing Image-Based Search...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(image_file.read())
            img_path = tmp.name
        answer, retrieved = generate_answer("Image Query", query_type="image", image_path=img_path, top_k=top_k)
        st.image(Image.open(image_file), caption="Uploaded Image", width=300)

    else:
        st.error("Please enter a query or upload an image.")
        st.stop()

    # Display answer
    st.subheader("💡 Generated Answer")
    st.write(answer)

    # Display retrieved chunks
    st.subheader("📚 Retrieved Chunks")
    for i, res in enumerate(retrieved):
        st.markdown(f"### Chunk {i+1} – Score: {res['score']:.4f}")
        st.write(res["metadata"]["chunk"])
        
        # If chunk has an image
        if "image_path" in res["metadata"]:
            try:
                st.image(res["metadata"]["image_path"], width=400)
            except:
                pass

st.sidebar.write("---")
st.sidebar.write("📝 Multimodal RAG System – Streamlit UI")
