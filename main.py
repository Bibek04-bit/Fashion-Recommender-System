# import streamlit as st
# import os
# from PIL import Image
# import numpy as np
# import pickle
# import tensorflow
# from tensorflow.keras.preprocessing import image
# from tensorflow.keras.layers import GlobalAveragePooling2D
# from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
# from numpy.linalg import norm
# from sklearn.neighbors import NearestNeighbors


# feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
# filenames = pickle.load(open('filenames.pkl', 'rb'))


# model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
# model.trainable = False
# model = tensorflow.keras.Sequential([
#     model,
#     GlobalAveragePooling2D()
# ]) 
# st.title('Fashion Recommender System')


# def save_uploaded_file(uploaded_file):
#     try:
#         with open(os.path.join('uploads',uploaded_file.name), 'wb') as f:
#             f.write(uploaded_file.getbuffer())
#         return 1
#     except:
#         return 0


# def feature_extraction(img_path, model):
#     img = image.load_img(img_path, target_size=(224, 224))
#     img_array = image.img_to_array(img)
#     expanded_img_array = np.expand_dims(img_array, axis=0)
#     preprocessed_img = preprocess_input(expanded_img_array)
#     result = model.predict(preprocessed_img, verbose=0).flatten()
#     normalized_result = result / norm(result)
#     return normalized_result



# def recommend(features, feature_list):
    
#     neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
#     neighbors.fit(feature_list)

#     distances, indices = neighbors.kneighbors([features])
#     return indices


# uploaded_file = st.file_uploader("Choose an image")
# if uploaded_file is not None:
#     if save_uploaded_file(uploaded_file):
#         display_image = Image.open(uploaded_file)
#         st.image(display_image)

#         features = feature_extraction(os.path.join("uploads",uploaded_file.name),model)
#         st.text(features)

#         indices = recommend(features, feature_list)

#         col1, col2, col3, col4, col5 = st.columns(5)

#         with col1:
#             st.image(filenames[indices[0][0]])
#         with col2:
#             st.image(filenames[indices[0][1]])
#         with col3:
#             st.image(filenames[indices[0][2]])
#         with col4:
#             st.image(filenames[indices[0][3]])
#         with col5:
#             st.image(filenames[indices[0][4]])

#     else:
#         st.header("Some error occured in file upload")



import streamlit as st
import os
from PIL import Image
import numpy as np
import pickle
import tensorflow
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from numpy.linalg import norm
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Look Search",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------
# Type system + palette
# ---------------------------------------------------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --paper: #ECEAE4;
    --ink: #22201C;
    --ink-soft: #6b6860;
    --accent: #4A3F55;
    --data: #8C4A3D;
    --line: #22201C22;
}

.stApp {
    background-color: var(--paper);
    color: var(--ink);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* kill default streamlit chrome that fights the design */
header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 3rem;
    max-width: 1100px;
}

.eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-bottom: 0.6rem;
}

.hero-title {
    font-family: 'Fraunces', serif;
    font-weight: 500;
    font-size: 3.2rem;
    line-height: 1.05;
    color: var(--ink);
    margin-bottom: 0.9rem;
    max-width: 640px;
}

.hero-rule {
    border: none;
    border-top: 1px solid var(--line);
    margin: 1.6rem 0 2.2rem 0;
}

.hero-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    color: var(--ink-soft);
    max-width: 480px;
    line-height: 1.5;
}

.field-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin-bottom: 0.5rem;
    margin-top: 0.4rem;
}


/* ============================= */
/* FILE UPLOADER */
/* ============================= */

div[data-testid="stFileUploader"] {
    background: transparent;
}

div[data-testid="stFileUploader"] section {
    background-color: transparent;
    border: 1px solid var(--ink);
    border-radius: 0;
}

div[data-testid="stFileUploader"] section > div {
    color: var(--ink-soft);
}

/* Upload button */
div[data-testid="stFileUploader"] button {
    background-color: var(--accent);
    color: white;
    border: 1px solid var(--accent);
    border-radius: 6px;
    font-family: 'Inter', sans-serif;
    font-weight: 500;
}

/* Upload button hover */
div[data-testid="stFileUploader"] button:hover {
    background-color: var(--ink);
    color: white;
    border-color: var(--ink);
}

/* Upload button text */
div[data-testid="stFileUploader"] button span {
    color: white;
}

/* Upload button icon */
div[data-testid="stFileUploader"] button svg {
    fill: white;
    color: white;
}


/* ============================= */
/* IMAGE */
/* ============================= */

div[data-testid="stImage"] img {
    border-radius: 0;
    border: 1px solid var(--line);
}


/* ============================= */
/* RESULTS */
/* ============================= */

.look-index {
    font-family: 'Fraunces', serif;
    font-size: 1.4rem;
    color: var(--ink);
    margin-top: 0.7rem;
    margin-bottom: 0.1rem;
}

.look-distance {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: var(--data);
}

.section-rule {
    border: none;
    border-top: 1px solid var(--line);
    margin: 2.4rem 0 1.6rem 0;
}

.empty-state {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    color: var(--ink-soft);
    border-left: 2px solid var(--ink);
    padding-left: 0.9rem;
    margin-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load model + precomputed data (unchanged logic)
# ---------------------------------------------------------
feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False
model = tensorflow.keras.Sequential([
    model,
    GlobalAveragePooling2D()
])

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown('<div class="eyebrow">Visual Search · ResNet50 Embeddings</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Find the look, not just the label.</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload a reference image. The system compares its embedding against the catalog and returns the five closest matches by Euclidean distance.</div>', unsafe_allow_html=True)
st.markdown('<hr class="hero-rule" />', unsafe_allow_html=True)


def save_uploaded_file(uploaded_file):
    try:
        with open(os.path.join('uploads', uploaded_file.name), 'wb') as f:
            f.write(uploaded_file.getbuffer())
        return 1
    except:
        return 0


def feature_extraction(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img, verbose=0).flatten()
    normalized_result = result / norm(result)
    return normalized_result


def recommend(features, feature_list):
    neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
    neighbors.fit(feature_list)

    distances, indices = neighbors.kneighbors([features])
    return indices, distances


# ---------------------------------------------------------
# Upload
# ---------------------------------------------------------
st.markdown('<div class="field-label">Reference Image</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Reference image uploader",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    if save_uploaded_file(uploaded_file):

        left, right = st.columns([1, 3])

        with left:
            display_image = Image.open(uploaded_file)
            st.image(display_image, use_container_width=True)

        with right:
            with st.spinner("Extracting features and searching catalog..."):
                features = feature_extraction(os.path.join("uploads", uploaded_file.name), model)
                indices, distances = recommend(features, feature_list)

            st.markdown(f'<div class="field-label">File</div>{uploaded_file.name}', unsafe_allow_html=True)
            with st.expander("Raw feature vector"):
                st.text(features)

        st.markdown('<hr class="section-rule" />', unsafe_allow_html=True)
        st.markdown('<div class="field-label">Closest Matches</div>', unsafe_allow_html=True)

        cols = st.columns(5)
        for i, col in enumerate(cols):
            with col:
                st.image(filenames[indices[0][i]], use_container_width=True)
                st.markdown(f'<div class="look-index">{i+1:02d}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="look-distance">d = {distances[0][i]:.3f}</div>', unsafe_allow_html=True)

    else:
        st.error("Upload failed — check the uploads/ directory exists and is writable.")
else:
    st.markdown('<div class="empty-state">No reference image yet. Upload one above to run the search.</div>', unsafe_allow_html=True)
