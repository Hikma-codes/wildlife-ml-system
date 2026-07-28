import os
import requests
import streamlit as st
from PIL import Image


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Wildlife AI",
    page_icon="🦁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# BACKEND CONFIGURATION
# ============================================================

API_BASE_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
)

PREDICT_URL = f"{API_BASE_URL}/predict"


# ============================================================
# ANIMAL INFORMATION
# ============================================================

ANIMAL_INFO = {
    "bear": {
        "emoji": "🐻",
        "habitat": "Forests and Mountains",
        "fact": "Bears can smell food from over a mile away.",
    },
    "bird": {
        "emoji": "🐦",
        "habitat": "Nearly Everywhere",
        "fact": "Birds are the only living descendants of dinosaurs.",
    },
    "cat": {
        "emoji": "🐱",
        "habitat": "Domestic and Wild Environments",
        "fact": "Cats spend around 70% of their lives asleep.",
    },
    "cow": {
        "emoji": "🐄",
        "habitat": "Grasslands and Farms",
        "fact": "Cows have nearly 360-degree panoramic vision.",
    },
    "deer": {
        "emoji": "🦌",
        "habitat": "Woodlands",
        "fact": "A deer's antlers can grow up to an inch per day.",
    },
    "dog": {
        "emoji": "🐕",
        "habitat": "Domestic Environments",
        "fact": "A dog's nose print is as unique as a human fingerprint.",
    },
    "dolphin": {
        "emoji": "🐬",
        "habitat": "Oceans and Seas",
        "fact": "Dolphins use unique signature whistles to identify one another.",
    },
    "elephant": {
        "emoji": "🐘",
        "habitat": "Savannas and Jungles",
        "fact": "Elephants can recognize themselves in a mirror.",
    },
    "giraffe": {
        "emoji": "🦒",
        "habitat": "African Savanna",
        "fact": "A giraffe's tongue can be up to 20 inches long.",
    },
    "horse": {
        "emoji": "🐎",
        "habitat": "Plains and Farms",
        "fact": "Horses can sleep both lying down and standing up.",
    },
    "kangaroo": {
        "emoji": "🦘",
        "habitat": "Australian Outback",
        "fact": "Kangaroos cannot walk backwards.",
    },
    "lion": {
        "emoji": "🦁",
        "habitat": "African Savanna",
        "fact": "A lion's roar can be heard from several miles away.",
    },
    "panda": {
        "emoji": "🐼",
        "habitat": "Bamboo Forests",
        "fact": "Pandas can spend up to 12 hours a day eating bamboo.",
    },
    "tiger": {
        "emoji": "🐯",
        "habitat": "Jungles and Forests",
        "fact": "Every tiger has a unique stripe pattern.",
    },
    "zebra": {
        "emoji": "🦓",
        "habitat": "African Grasslands",
        "fact": "Every zebra has a unique stripe pattern.",
    },
}


def get_animal_info(name):
    name = str(name).strip().lower()

    return ANIMAL_INFO.get(
        name,
        {
            "emoji": "🐾",
            "habitat": "Unknown",
            "fact": "Every animal has a unique story worth discovering.",
        },
    )


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ========================================================
       MAIN COLORS
    ======================================================== */

    :root {
        --background: #071812;
        --surface: #0d241a;
        --surface-light: #123322;
        --border: #284636;
        --text: #f5f7f5;
        --muted: #c0cec4;
        --gold: #d8b45c;
    }


    /* ========================================================
       GLOBAL APP BACKGROUND
    ======================================================== */

    .stApp {
        background-color: #071812 !important;
        color: #f5f7f5 !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #071812 !important;
    }

    [data-testid="stMain"] {
        background-color: #071812 !important;
    }


    /* ========================================================
       TOP STREAMLIT HEADER
       This fixes the white area around Deploy / Stop
    ======================================================== */

    [data-testid="stHeader"] {
        background-color: #071812 !important;
        border-bottom: 1px solid #284636 !important;
    }

    [data-testid="stToolbar"] {
        background-color: #071812 !important;
    }

    [data-testid="stToolbar"] button {
        color: #ffffff !important;
    }

    [data-testid="stDecoration"] {
        background-color: #071812 !important;
    }


    /* ========================================================
       GENERAL TEXT
    ======================================================== */

    body,
    p,
    label,
    span,
    div {
        color: #f5f7f5;
    }

    .main .block-container {
        max-width: 1250px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }


    /* ========================================================
       SIDEBAR
    ======================================================== */

    [data-testid="stSidebar"] {
        background-color: #06130e !important;
        border-right: 1px solid #284636;
    }

    [data-testid="stSidebar"] * {
        color: #f5f7f5 !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }

    .sidebar-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .sidebar-subtitle {
        font-size: 0.95rem;
        color: #c0cec4 !important;
        line-height: 1.5;
        margin-bottom: 1.5rem;
    }

    .sidebar-section-title {
        color: #d8b45c !important;
        font-size: 0.9rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 1.5rem;
        margin-bottom: 0.7rem;
    }

    .sidebar-body {
        color: #d0dbd3 !important;
        font-size: 0.95rem;
        line-height: 1.9;
    }


    /* ========================================================
       HEADINGS
    ======================================================== */

    h1 {
        color: #ffffff !important;
        font-size: 3rem !important;
        font-weight: 800 !important;
        line-height: 1.2 !important;
    }

    h2 {
        color: #ffffff !important;
        font-size: 2rem !important;
        font-weight: 750 !important;
    }

    h3 {
        color: #ffffff !important;
        font-size: 1.35rem !important;
        font-weight: 700 !important;
    }

    p {
        color: #c0cec4 !important;
        font-size: 1.05rem;
        line-height: 1.7;
    }


    /* ========================================================
       HERO SECTION
    ======================================================== */

    .hero-title {
        font-size: 3.4rem;
        font-weight: 800;
        line-height: 1.15;
        color: #ffffff !important;
        margin-bottom: 1rem;
    }

    .hero-highlight {
        color: #d8b45c !important;
    }

    .hero-description {
        max-width: 800px;
        color: #c4d0c7 !important;
        font-size: 1.15rem;
        line-height: 1.8;
    }


    /* ========================================================
       UPLOAD BOX
    ======================================================== */

    [data-testid="stFileUploader"] {
        background-color: #0d241a !important;
        border: 2px dashed #42614e !important;
        border-radius: 14px !important;
        padding: 1.2rem !important;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: #d8b45c !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #0d241a !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #f5f7f5 !important;
    }


    /* ========================================================
       BUTTONS
    ======================================================== */

    .stButton > button {
        width: 100%;
        min-height: 3.4rem;
        border-radius: 10px;
        border: 1px solid #d8b45c;
        background-color: #d8b45c;
        color: #071812 !important;
        font-size: 1.05rem;
        font-weight: 800;
    }

    .stButton > button:hover {
        background-color: #e4c777;
        border-color: #e4c777;
        color: #071812 !important;
    }


    /* ========================================================
       IMAGE
    ======================================================== */

    [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #284636;
    }


    /* ========================================================
       INFORMATION BOX
    ======================================================== */

    .info-box {
        background-color: #0d241a;
        border: 1px solid #284636;
        border-radius: 12px;
        padding: 1.5rem;
    }

    .info-label {
        color: #aebdb3 !important;
        font-size: 0.85rem;
        margin-top: 0.8rem;
        margin-bottom: 0.2rem;
    }

    .info-value {
        color: #ffffff !important;
        font-size: 1rem;
        font-weight: 600;
    }


    /* ========================================================
       RESULT AREA
    ======================================================== */

    .result-container {
        background-color: #0d241a;
        border: 1px solid #d8b45c;
        border-radius: 14px;
        padding: 2rem;
        margin-top: 2rem;
    }

    .result-label {
        color: #d8b45c !important;
        font-size: 0.85rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    .result-animal {
        color: #ffffff !important;
        font-size: 2.8rem;
        font-weight: 800;
        margin-top: 0.5rem;
    }

    .result-habitat {
        color: #c0cec4 !important;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    .result-fact {
        color: #e4e9e5 !important;
        font-size: 1rem;
        line-height: 1.7;
        margin-top: 1rem;
    }


    /* ========================================================
       METRICS
    ======================================================== */

    [data-testid="stMetric"] {
        background-color: #0d241a;
        border: 1px solid #284636;
        padding: 1.2rem;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #b8c8bd !important;
        font-size: 0.95rem !important;
    }

    [data-testid="stMetricValue"] {
        color: #d8b45c !important;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
    }


    /* ========================================================
       PROGRESS BARS
    ======================================================== */

    [data-testid="stProgressBar"] {
        background-color: #1a3426 !important;
    }

    [data-testid="stProgressBar"] > div > div {
        background-color: #d8b45c !important;
    }


    /* ========================================================
       ALERTS
    ======================================================== */

    [data-testid="stAlert"] {
        border-radius: 10px;
    }


    /* ========================================================
       FOOTER
    ======================================================== */

    .footer {
        text-align: center;
        color: #82968a !important;
        font-size: 0.85rem;
        margin-top: 4rem;
        padding-top: 1.5rem;
        border-top: 1px solid #284636;
    }


    /* ========================================================
       MOBILE
    ======================================================== */

    @media (max-width: 768px) {

        h1 {
            font-size: 2.3rem !important;
        }

        .hero-title {
            font-size: 2.4rem;
        }

        .hero-description {
            font-size: 1rem;
        }

        .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">🦁 Wildlife AI</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-subtitle">'
        'Intelligent wildlife image classification powered by machine learning.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-section-title">Model Overview</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-body">
        <b>Architecture:</b> MobileNetV2<br>
        <b>Method:</b> Transfer Learning<br>
        <b>Input:</b> 224 × 224 RGB<br>
        <b>Classes:</b> 15 wildlife categories<br>
        <b>Validation Accuracy:</b> 86.62%
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-section-title">Technology</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-body">
        FastAPI — Backend<br>
        Streamlit — Frontend<br>
        Docker — Deployment
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-section-title">Supported Animals</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-body">
        🐻 Bear<br>
        🐦 Bird<br>
        🐱 Cat<br>
        🐄 Cow<br>
        🦌 Deer<br>
        🐕 Dog<br>
        🐬 Dolphin<br>
        🐘 Elephant<br>
        🦒 Giraffe<br>
        🐎 Horse<br>
        🦘 Kangaroo<br>
        🦁 Lion<br>
        🐼 Panda<br>
        🐯 Tiger<br>
        🦓 Zebra
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN HERO
# ============================================================

st.markdown(
    '<div class="hero-title">'
    'Discover the Wild.<br>'
    '<span class="hero-highlight">Powered by AI.</span>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero-description">'
    'Upload a wildlife photograph and let our machine-learning '
    'system identify the animal. The model analyzes the image '
    'and provides its prediction, confidence level, and most '
    'likely alternative classifications.'
    '</div>',
    unsafe_allow_html=True,
)

st.write("")


# ============================================================
# UPLOAD SECTION
# ============================================================

st.header("Identify a Wildlife Animal")

st.write(
    "Upload a clear image of an animal from the supported classes."
)

uploaded_file = st.file_uploader(
    "Choose a wildlife image",
    type=["jpg", "jpeg", "png"],
)


# ============================================================
# IMAGE PROCESSING
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.write("")

    image_col, details_col = st.columns(
        [1.3, 1],
        gap="large",
    )

    # ========================================================
    # IMAGE PREVIEW
    # ========================================================

    with image_col:

        st.subheader("Image Preview")

        st.image(
            image,
            use_container_width=True,
        )

    # ========================================================
    # IMAGE DETAILS
    # ========================================================

    with details_col:

        st.subheader("Image Information")

        st.markdown(
            '<div class="info-box">',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-label">File Name</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="info-value">{uploaded_file.name}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-label">Image Dimensions</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="info-value">'
            f'{image.width} × {image.height} pixels'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-label">Model Input</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-value">224 × 224 RGB</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-label">Supported Classes</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-value">15 wildlife categories</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True,
        )

        st.write("")

        classify_clicked = st.button(
            "Analyze Image",
            key="classify_button",
        )

    # ========================================================
    # PREDICTION
    # ========================================================

    if classify_clicked:

        with st.spinner(
            "Analyzing your image..."
        ):

            try:

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type,
                    )
                }

                response = requests.post(
                    PREDICT_URL,
                    files=files,
                    timeout=120,
                )

                # ====================================================
                # SUCCESS
                # ====================================================

                if response.status_code == 200:

                    result = response.json()

                    predicted_class = result.get(
                        "predicted_class",
                        "Unknown",
                    )

                    confidence = float(
                        result.get(
                            "confidence",
                            0,
                        )
                    )

                    top_predictions = result.get(
                        "top_predictions",
                        [],
                    )

                    animal = get_animal_info(
                        predicted_class
                    )

                    # =================================================
                    # MAIN RESULT
                    # =================================================

                    st.write("")

                    st.markdown(
                        '<div class="result-container">',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="result-label">'
                        'AI Prediction'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f'<div class="result-animal">'
                        f'{animal["emoji"]} {predicted_class}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f'<div class="result-habitat">'
                        f'Habitat: {animal["habitat"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f'<div class="result-fact">'
                        f'<b>Did you know?</b> {animal["fact"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    # =================================================
                    # CONFIDENCE
                    # =================================================

                    st.write("")

                    confidence_col, status_col = st.columns(
                        [1, 2],
                        gap="large",
                    )

                    with confidence_col:

                        st.metric(
                            "Model Confidence",
                            f"{confidence:.2f}%",
                        )

                    with status_col:

                        if confidence >= 80:

                            st.success(
                                "The model shows high confidence "
                                "in this prediction."
                            )

                        elif confidence >= 50:

                            st.info(
                                "The model shows moderate confidence. "
                                "Similar animals may also be possible."
                            )

                        else:

                            st.warning(
                                "The model has low confidence. "
                                "A clearer image may improve the result."
                            )

                    # =================================================
                    # ALTERNATIVE PREDICTIONS
                    # =================================================

                    if top_predictions:

                        st.write("")

                        st.header(
                            "Other Possible Classifications"
                        )

                        st.write(
                            "These are the other animal classes "
                            "the model considered most likely."
                        )

                        for rank, prediction in enumerate(
                            top_predictions,
                            start=1,
                        ):

                            animal_name = prediction.get(
                                "class",
                                "Unknown",
                            )

                            score = float(
                                prediction.get(
                                    "confidence",
                                    0,
                                )
                            )

                            animal_data = get_animal_info(
                                animal_name
                            )

                            st.write(
                                f"**{rank}. "
                                f"{animal_data['emoji']} "
                                f"{animal_name}**"
                            )

                            st.progress(
                                min(
                                    max(
                                        score / 100,
                                        0.0,
                                    ),
                                    1.0,
                                )
                            )

                            st.caption(
                                f"{score:.2f}% confidence"
                            )

                # ====================================================
                # BACKEND ERROR
                # ====================================================

                else:

                    st.error(
                        f"The prediction service returned "
                        f"HTTP {response.status_code}."
                    )

                    with st.expander(
                        "Technical Error Details"
                    ):

                        st.code(
                            response.text
                        )

            # ========================================================
            # CONNECTION ERROR
            # ========================================================

            except requests.exceptions.ConnectionError:

                st.error(
                    "Unable to connect to the AI prediction service."
                )

                st.info(
                    f"The application is trying to connect to "
                    f"{PREDICT_URL}. Please make sure the FastAPI "
                    f"backend is running."
                )

            # ========================================================
            # TIMEOUT ERROR
            # ========================================================

            except requests.exceptions.Timeout:

                st.error(
                    "The prediction request timed out."
                )

                st.info(
                    "The model may still be loading or processing "
                    "the image. Please wait and try again."
                )

            # ========================================================
            # OTHER ERRORS
            # ========================================================

            except Exception as e:

                st.error(
                    "An unexpected error occurred."
                )

                with st.expander(
                    "Technical Error Details"
                ):

                    st.code(
                        str(e)
                    )


# ============================================================
# EMPTY STATE
# ============================================================

else:

    st.write("")

    st.info(
        "Upload an image above to begin wildlife identification."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    'Wildlife AI Classifier · MobileNetV2 Transfer Learning · '
    'FastAPI · Streamlit · Docker'
    '</div>',
    unsafe_allow_html=True,
)
