
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from pathlib import Path
from io import BytesIO


 # 1. PAGE CONFIG
 
st.set_page_config(
    page_title="FashionVision AI",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded"
)


 # 2. CONFIGURATION
 
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATHS = {
    "CNN": MODEL_DIR / "fashion_mnist_cnn.keras",
    "ANN": MODEL_DIR / "fashion_mnist_ann.keras"
}

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

CLASS_EMOJIS = [
    "👕", "👖", "🧥", "👗", "🧥",
    "🩴", "👔", "👟", "👜", "🥾"
]


 # 3. THEME
 
st.markdown("""
<style>
    .stApp {
        background-color: #0b1120;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }

    h1, h2, h3 {
        color: #f8fafc;
    }

    .hero-caption {
        color: #94a3b8;
        font-size: 16px;
    }

    .muted {
        color: #94a3b8;
    }

    div[data-testid="stMetric"] {
        background: #151f32;
        border: 1px solid #293750;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stFileUploader"] {
        background: #151f32;
        border: 1px dashed #475569;
        padding: 12px;
        border-radius: 12px;
    }

    .stButton button {
        border-radius: 10px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


 # 4. LOAD MODEL
 
@st.cache_resource
def load_model(model_path):

    return tf.keras.models.load_model(
        str(model_path),
        compile=False
    )


 # 5. PREPROCESS IMAGE
 
def preprocess_image(image, mode):

    image = ImageOps.exif_transpose(image)
    image = image.convert("L")

    img = np.array(image).astype(np.float32)

    if mode == "Real-world photo (Experimental)":

        # Estimate background from image borders
        borders = np.concatenate([
            img[0, :],
            img[-1, :],
            img[:, 0],
            img[:, -1]
        ])

        background = np.median(borders)

        difference = np.abs(img - background)

        mask = difference > 25
        coords = np.argwhere(mask)

        if len(coords) < 10:
            raise ValueError(
                "Object detection failed. Try another image."
            )

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0) + 1

        img = difference[
            y_min:y_max,
            x_min:x_max
        ]

        max_value = np.percentile(img, 99)

        if max_value > 0:
            img = np.clip(
                img / max_value * 255,
                0,
                255
            )

    processed = Image.fromarray(
        np.uint8(np.clip(img, 0, 255))
    )

    # Resize maintaining aspect ratio
    processed.thumbnail((20, 20))

    # Center on 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - processed.width) // 2
    y = (28 - processed.height) // 2

    canvas.paste(processed, (x, y))

    array = np.array(canvas).astype(
        np.float32
    ) / 255.0

    return array, canvas


 # 6. PREDICTION
 
def predict(model, image_array):

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    if len(input_shape) == 4:
        model_input = image_array.reshape(
            1, 28, 28, 1
        )

    elif len(input_shape) == 3:
        model_input = image_array.reshape(
            1, 28, 28
        )

    else:
        raise ValueError(
            f"Unsupported model input: {input_shape}"
        )

    probabilities = model.predict(
        model_input,
        verbose=0
    )[0]

    probabilities = np.asarray(
        probabilities,
        dtype=np.float32
    )

    if len(probabilities) != 10:
        raise ValueError(
            "Expected 10 output classes."
        )

    predicted_index = int(
        np.argmax(probabilities)
    )

    top_indices = np.argsort(
        probabilities
    )[::-1][:3]

    return predicted_index, probabilities, top_indices


 # 7. SIDEBAR
 
with st.sidebar:

    st.title("👕 FashionVision")

    st.caption("AI Image Classification Platform")

    st.divider()

    st.subheader("⚙️ Configuration")

    selected_model = st.selectbox(
        "Select Model",
        ["CNN", "ANN"]
    )

    st.divider()

    st.subheader("🖼️ Image Settings")

    image_mode = st.radio(
        "Input Image Type",
        [
            "Fashion-MNIST-style image",
            "Real-world photo (Experimental)"
        ]
    )

    st.divider()

    st.subheader("🧠 Model Information")

    if selected_model == "CNN":

        st.info(
            """
            **Convolutional Neural Network**

            - Convolutional feature extraction
            - Spatial pattern recognition
            - Image classification
            """
        )

    else:

        st.info(
            """
            **Artificial Neural Network**

            - Fully connected layers
            - Flattened image input
            - Baseline classification
            """
        )

    st.divider()

    st.caption("Built with TensorFlow & Streamlit")


 # 8. HEADER
 
header_left, header_right = st.columns(
    [4, 1]
)

with header_left:

    st.title("👕 FashionVision AI")

    st.markdown(
        '<p class="hero-caption">'
        'Deep Learning Based Fashion Image Classification'
        '</p>',
        unsafe_allow_html=True
    )

with header_right:

    st.write("")
    st.write("")
    st.success("● System Ready")


st.divider()


 # 9. OVERVIEW
 
st.subheader("📊 Dashboard Overview")

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("Available Models", "02", "ANN + CNN")

with m2:
    st.metric("Fashion Classes", "10")

with m3:
    st.metric("Input Resolution", "28 × 28")

with m4:
    st.metric("Selected Model", selected_model)


st.divider()


 # 10. IMAGE UPLOAD
 
st.subheader("📤 Upload Your Image")

upload_tab, camera_tab = st.tabs([
    "📁 Upload Image",
    "📷 Camera"
])

with upload_tab:

    uploaded_file = st.file_uploader(
        "Choose a clothing image",
        type=["png", "jpg", "jpeg"],
        help="Upload an image to classify."
    )

with camera_tab:

    camera_file = st.camera_input(
        "Capture a clothing image"
    )

image_source = uploaded_file or camera_file


 # 11. IMAGE ANALYSIS
 
if image_source is not None:

    try:

        original_image = Image.open(
            image_source
        )

        image_array, processed_image = preprocess_image(
            original_image,
            image_mode
        )

        st.divider()

        st.subheader("🔍 Image Analysis")

        original_col, processed_col = st.columns(2)

        with original_col:

            with st.container(border=True):

                st.markdown("#### Original Image")

                st.image(
                    original_image,
                    use_container_width=True
                )

                st.caption(
                    f"Resolution: {original_image.width} × "
                    f"{original_image.height}"
                )

        with processed_col:

            with st.container(border=True):

                st.markdown("#### Model Input")

                st.image(
                    processed_image,
                    width=220
                )

                st.caption(
                    "28 × 28 Grayscale Image"
                )

        # Load model
        model_path = MODEL_PATHS[selected_model]

        if not model_path.exists():

            st.error(
                f"Model file not found: {model_path}"
            )

            st.stop()

        with st.spinner(
            f"Loading {selected_model} model..."
        ):

            model = load_model(model_path)

        with st.spinner("Analyzing image..."):

            predicted_index, probabilities, top_indices = (
                predict(model, image_array)
            )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index] * 100
        )

        # 12. PREDICTION RESULT

        st.divider()

        st.subheader("🎯 Prediction Results")

        result_col, confidence_col = st.columns(2)

        with result_col:

            with st.container(border=True):

                st.markdown("##### Predicted Category")

                st.title(
                    f"{CLASS_EMOJIS[predicted_index]} "
                    f"{predicted_class}"
                )

                st.caption(
                    f"Model: {selected_model}"
                )

        with confidence_col:

            with st.container(border=True):

                st.markdown("##### Confidence Score")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    float(np.clip(confidence / 100, 0, 1))
                )

        st.warning(
            "Confidence is not a guarantee of correctness. "
            "This model was trained on Fashion-MNIST, not "
            "general real-world product photographs."
        )

        # 13. TOP 3

        st.divider()

        st.subheader("🏆 Top 3 Predictions")

        for rank, index in enumerate(
            top_indices,
            start=1
        ):

            score = float(
                probabilities[index] * 100
            )

            left, right = st.columns([5, 1])

            with left:

                st.write(
                    f"**{rank}. {CLASS_EMOJIS[index]} "
                    f"{CLASS_NAMES[index]}**"
                )

                st.progress(
                    float(np.clip(score / 100, 0, 1))
                )

            with right:

                st.write(f"**{score:.2f}%**")

        # 14. CHART

        st.divider()

        st.subheader("📈 Class Probability Analysis")

        chart_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Probability": probabilities * 100
        })

        chart_df = chart_df.sort_values(
            "Probability",
            ascending=False
        )

        st.bar_chart(
            chart_df.set_index("Class"),
            horizontal=True
        )

        # 15. DETAILED TABLE

        with st.expander("📋 View All Predictions"):

            table_df = chart_df.copy()

            table_df["Probability"] = (
                table_df["Probability"].map(
                    lambda x: f"{x:.2f}%"
                )
            )

            st.dataframe(
                table_df,
                use_container_width=True,
                hide_index=True
            )

        # 16. DOWNLOAD

        buffer = BytesIO()

        processed_image.save(
            buffer,
            format="PNG"
        )

        st.download_button(
            "⬇️ Download Processed Image",
            data=buffer.getvalue(),
            file_name="fashionvision_processed.png",
            mime="image/png"
        )

    except Exception as error:

        st.error(f"Error: {error}")

        st.info(
            "Please check the uploaded image and model files."
        )

else:

    st.divider()

    with st.container(border=True):

        st.subheader("👕 Ready to Classify?")

        st.write(
            "Upload or capture a fashion image to see "
            "the AI model's prediction."
        )

        st.caption(
            "Supported formats: JPG, JPEG and PNG"
        )


 # 17. FOOTER
 
st.divider()

footer_left, footer_right = st.columns(2)

with footer_left:

    st.caption(
        "FashionVision AI | Deep Learning Project"
    )

with footer_right:

    st.caption(
        "Python • TensorFlow • Keras • Streamlit"
    )
