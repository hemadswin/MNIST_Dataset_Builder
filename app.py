import streamlit as st
import pandas as pd
import numpy as np
import cv2
import os
from datetime import datetime
from streamlit_drawable_canvas import st_canvas

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="MNIST Dataset Builder",
    layout="wide"
)

# ==================================================
# FILE CONFIG
# ==================================================

DATASET_FILE = os.path.join(
    os.path.dirname(__file__),
    "dataset.csv"
)

# ==================================================
# SESSION STATE
# ==================================================

if "current_digit" not in st.session_state:
    st.session_state.current_digit = 0

# ==================================================
# TITLE
# ==================================================

st.title("MNIST Dataset Builder")

# ==================================================
# USER INPUT
# ==================================================

user_name = st.text_input(
    "Enter Your Name"
)

if user_name:
    st.success(f"Welcome, {user_name}")


# ==================================================
# COLLECTION COMPLETE
# ==================================================

if st.session_state.current_digit > 9:

    st.balloons()

    st.success(
        "🎉 Collection Complete! Thank you for contributing."
    )

# ==================================================
# PROGRESS BAR
# ==================================================

progress = min(
    st.session_state.current_digit / 10,
    1.0
)

st.progress(progress)

st.write(
    f"Progress: {min(st.session_state.current_digit,10)}/10"
)

# ==================================================
# CURRENT DIGIT
# ==================================================

if st.session_state.current_digit <= 9:

    st.subheader(
        f"Please Draw Digit: {st.session_state.current_digit}"
    )

# ==================================================
# CANVAS + PREVIEW
# ==================================================

mnist_image = None
flattened_image = None

if st.session_state.current_digit <= 9:

    col1, col2 = st.columns([3, 1])

    with col1:

        canvas_result = st_canvas(
            fill_color="black",
            stroke_width=12,
            stroke_color="white",
            background_color="black",
            width=280,
            height=280,
            drawing_mode="freedraw",
            key=f"canvas_{st.session_state.current_digit}"
        )

    with col2:

        st.write("MNIST Preview")

        if canvas_result.image_data is not None:

            image = canvas_result.image_data.astype("uint8")

            gray_image = cv2.cvtColor(
                image,
                cv2.COLOR_RGBA2GRAY
            )

            mnist_image = cv2.resize(
                gray_image,
                (28, 28),
                interpolation=cv2.INTER_AREA
            )

            flattened_image = mnist_image.flatten()

            st.image(
                mnist_image,
                width=120
            )

# ==================================================
# SAVE BUTTON
# ==================================================

if (
    st.session_state.current_digit <= 9
    and st.button("Save Digit")
):

    if not user_name.strip():

        st.error(
            "Please enter your name."
        )

        st.stop()

    if flattened_image is None:

        st.error(
            "Please draw a digit first."
        )

        st.stop()

    if len(flattened_image) != 784:

        st.error(
            "Invalid image size."
        )

        st.stop()

    # ==============================================
    # SAMPLE ID
    # ==============================================

    if os.path.exists(DATASET_FILE):

        existing_df = pd.read_csv(DATASET_FILE)

        sample_id = len(existing_df) + 1

    else:

        sample_id = 1

    # ==============================================
    # TIMESTAMP
    # ==============================================

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    # ==============================================
    # ROW
    # ==============================================

    row = [
        sample_id,
        timestamp,
        user_name,
        st.session_state.current_digit
    ] + flattened_image.tolist()

    columns = (
        [
            "sample_id",
            "timestamp",
            "user_name",
            "label"
        ]
        +
        [
            f"pixel_{i}"
            for i in range(1, 785)
        ]
    )

    df_new = pd.DataFrame(
        [row],
        columns=columns
    )

    # ==============================================
    # SAVE CSV
    # ==============================================

    if os.path.exists(DATASET_FILE):

        df_new.to_csv(
            DATASET_FILE,
            mode="a",
            header=False,
            index=False
        )

    else:

        df_new.to_csv(
            DATASET_FILE,
            index=False
        )

    st.session_state.current_digit += 1

    st.rerun()

# ==================================================
# DATASET DASHBOARD
# ==================================================

st.divider()

st.header("Dataset Dashboard")

if os.path.exists(DATASET_FILE):

    df = pd.read_csv(DATASET_FILE)

    total_samples = len(df)

    total_contributors = df["user_name"].nunique()

    if user_name:

        user_samples = df[
            df["user_name"] == user_name
        ]

        your_contributions = len(user_samples)

    else:

        user_samples = pd.DataFrame()

        your_contributions = 0

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Samples",
        total_samples
    )

    c2.metric(
        "Contributors",
        total_contributors
    )

    c3.metric(
        "Your Contributions",
        your_contributions
    )

    # ==============================================
    # USER RECORDS
    # ==============================================

    if user_name and len(user_samples) > 0:

        st.subheader(
            "Your Contributions"
        )

        st.dataframe(
            user_samples[
                [
                    "sample_id",
                    "timestamp",
                    "label"
                ]
            ],
            use_container_width=True
        )

    # ==============================================
    # DATASET PREVIEW
    # ==============================================

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    # ==============================================
    # DOWNLOAD DATASET
    # ==============================================

    with open(DATASET_FILE, "rb") as file:

        st.download_button(
            label="Download Dataset CSV",
            data=file,
            file_name="dataset.csv",
            mime="text/csv"
        )

else:

    st.info(
        "No dataset found. Start collecting samples."
    )