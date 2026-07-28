import requests
import streamlit as st


st.set_page_config(
    page_title="Wildlife ML System",
    page_icon="🦁",
    layout="centered",
)


st.title("🦁 Wildlife ML System")

st.write(
    "Upload a wildlife image to classify it "
    "using the trained machine learning model."
)


api_url = st.text_input(
    "API URL",
    value="http://127.0.0.1:8000",
)


uploaded_file = st.file_uploader(
    "Upload a wildlife image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "bmp",
        "webp",
    ],
)


if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded image",
        use_container_width=True,
    )

    if st.button(
        "Predict Wildlife",
        type="primary",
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
                f"{api_url}/predict",
                files=files,
                timeout=120,
            )

            if response.status_code == 200:

                result = response.json()

                st.success(
                    "Prediction completed!"
                )

                st.metric(
                    "Predicted Class",
                    result["predicted_class"],
                )

                st.metric(
                    "Confidence",
                    f"{result['confidence_percentage']}%",
                )

                st.write(
                    "Status:",
                    result["status"],
                )

            else:

                st.error(
                    f"API Error: {response.text}"
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to the "
                "FastAPI server. Make sure "
                "the API is running."
            )

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )
