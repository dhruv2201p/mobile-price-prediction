import streamlit as st
import pandas as pd
import pickle


# =========================================================
# LOAD MODEL
# =========================================================

with open("data/best_xgboost_model.pkl", "rb") as file:
    model = pickle.load(file)


# =========================================================
# LOAD ENCODER
# =========================================================

with open("data/encoder.pkl", "rb") as file:
    encoder = pickle.load(file)


# =========================================================
# LOAD FEATURE COLUMNS
# =========================================================

with open("data/feature_columns.pkl", "rb") as file:
    feature_columns = pickle.load(file)


# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    "data/preprocessed_mobile.csv"
)

df.columns = df.columns.str.strip()

df["network_gprs"] = df["network_gprs"].str.strip()
df["network_edge"] = df["network_edge"].str.strip()
df["launch_status"] = df["launch_status"].str.strip()


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Mobile Price Prediction",
    page_icon="📱",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================

st.title("📱 Mobile Price Prediction")

st.write(
    "Select a mobile and enter its important specifications "
    "to predict the estimated price."
)

st.divider()


# =========================================================
# BRAND
# =========================================================

oem = st.selectbox(
    "Brand",
    sorted(df["oem"].dropna().unique())
)


# =========================================================
# MODEL
# =========================================================

available_models = sorted(
    df[df["oem"] == oem]["model"].dropna().unique()
)

model_name = st.selectbox(
    "Model",
    available_models
)


# =========================================================
# SELECTED PHONE
# =========================================================

selected_phone = df[
    (df["oem"] == oem) &
    (df["model"] == model_name)
].iloc[0]


# =========================================================
# IMPORTANT USER INPUTS
# =========================================================

st.divider()

st.subheader("📱 Important Specifications")


col1, col2 = st.columns(2)


# =========================================================
# COLUMN 1
# =========================================================

with col1:

    body_weight = st.number_input(
        "Body Weight (g)",
        min_value=0.0,
        value=float(selected_phone["body_weight(g)"]),
        step=1.0
    )

    display_size = st.number_input(
        "Display Size (inches)",
        min_value=0.0,
        value=float(
            selected_phone["display_size(inches)"]
        ),
        step=0.1
    )

    main_camera = st.number_input(
        "Main Camera (MP)",
        min_value=0.0,
        value=float(
            selected_phone["main_camera_single(MP)"]
        ),
        step=1.0
    )

    selfie_camera = st.number_input(
        "Selfie Camera (MP)",
        min_value=0.0,
        value=float(
            selected_phone["selfie_camera_single(MP)"]
        ),
        step=1.0
    )

    launch_year = st.number_input(
        "Launch Year",
        min_value=1990.0,
        max_value=2035.0,
        value=float(selected_phone["launch_year"]),
        step=1.0
    )


# =========================================================
# COLUMN 2
# =========================================================

with col2:

    resolution_width = st.number_input(
        "Resolution Width (pixels)",
        min_value=0,
        value=int(
            selected_phone["resolution_width"]
        ),
        step=1
    )

    resolution_height = st.number_input(
        "Resolution Height (pixels)",
        min_value=0,
        value=int(
            selected_phone["resolution_height"]
        ),
        step=1
    )

    ppi = st.number_input(
        "Pixel Density (PPI)",
        min_value=0.0,
        value=float(selected_phone["ppi"]),
        step=1.0
    )

    battery_capacity = st.number_input(
        "Battery Capacity (mAh)",
        min_value=0.0,
        value=float(
            selected_phone["battery_capacity"]
        ),
        step=100.0
    )

    bluetooth_version = st.number_input(
        "Bluetooth Version",
        min_value=0.0,
        value=float(
            selected_phone["bluetooth_version"]
        ),
        step=0.1
    )


# =========================================================
# MEMORY
# =========================================================

st.divider()

st.subheader("💾 Memory")


col3, col4 = st.columns(2)


with col3:

    ram = st.number_input(
        "RAM (GB)",
        min_value=0.0,
        value=float(
            selected_phone["RAM(GB)"]
        ),
        step=1.0
    )


with col4:

    storage = st.number_input(
        "Storage (GB)",
        min_value=0.0,
        value=float(
            selected_phone["Storage(GB)"]
        ),
        step=8.0
    )


# =========================================================
# PREDICT BUTTON
# =========================================================

st.divider()

predict = st.button(
    "🔮 Predict Mobile Price",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict:

    # -----------------------------------------------------
    # CREATE INPUT DATA
    # -----------------------------------------------------

    input_data = pd.DataFrame([{

        # =========================
        # CATEGORICAL FEATURES
        # =========================

        "oem": oem,

        "model": model_name,

        "network_gprs":
            selected_phone["network_gprs"],

        "network_edge":
            selected_phone["network_edge"],

        "launch_status":
            selected_phone["launch_status"],


        # =========================
        # USER INPUT FEATURES
        # =========================

        "body_weight(g)": body_weight,

        "display_size(inches)": display_size,

        "main_camera_single(MP)": main_camera,

        "selfie_camera_single(MP)": selfie_camera,

        "launch_year": launch_year,

        "resolution_width":
            resolution_width,

        "resolution_height":
            resolution_height,

        "ppi": ppi,

        "battery_capacity":
            battery_capacity,

        "bluetooth_version":
            bluetooth_version,

        "RAM(GB)": ram,

        "Storage(GB)": storage,


        # =========================
        # AUTO-FILLED FEATURES
        # =========================

        "headphone_jack":
            selected_phone["headphone_jack"],

        "camera_led_flash":
            selected_phone["camera_led_flash"],

        "camera_hdr":
            selected_phone["camera_hdr"],

        "camera_panorama":
            selected_phone["camera_panorama"],

        "camera_xenon":
            selected_phone["camera_xenon"],

        "2G":
            selected_phone["2G"],

        "3G":
            selected_phone["3G"],

        "4G":
            selected_phone["4G"],

        "5G":
            selected_phone["5G"],

        "single_sim":
            selected_phone["single_sim"],

        "dual_sim":
            selected_phone["dual_sim"],

        "esim":
            selected_phone["esim"],

        "nano_sim":
            selected_phone["nano_sim"],

        "micro_sim":
            selected_phone["micro_sim"],

        "mini_sim":
            selected_phone["mini_sim"],

        "amoled":
            selected_phone["amoled"],

        "oled":
            selected_phone["oled"],

        "ips":
            selected_phone["ips"],

        "tft":
            selected_phone["tft"],

        "usb_type_c":
            selected_phone["usb_type_c"],

        "micro_usb":
            selected_phone["micro_usb"],

        "fingerprint":
            selected_phone["fingerprint"],

        "gyroscope":
            selected_phone["gyroscope"],

        "accelerometer":
            selected_phone["accelerometer"],

        "proximity":
            selected_phone["proximity"],

        "compass":
            selected_phone["compass"],

        "video_resolution":
            selected_phone["video_resolution"],

        "video_fps":
            selected_phone["video_fps"],

        "removable_battery":
            selected_phone["removable_battery"]

    }])


    # =====================================================
    # CATEGORICAL COLUMNS
    # =====================================================

    categorical_columns = [
        "oem",
        "model",
        "network_gprs",
        "network_edge",
        "launch_status"
    ]


    # =====================================================
    # NUMERICAL COLUMNS
    # =====================================================

    numerical_columns = [
        col
        for col in input_data.columns
        if col not in categorical_columns
    ]


    # =====================================================
    # ONE HOT ENCODING
    # =====================================================

    try:

        encoded = encoder.transform(
            input_data[categorical_columns]
        )

        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()


        encoded_columns = (
            encoder.get_feature_names_out(
                categorical_columns
            )
        )


        encoded_df = pd.DataFrame(
            encoded,
            columns=encoded_columns,
            index=input_data.index
        )


        # =================================================
        # COMBINE NUMERICAL + ENCODED FEATURES
        # =================================================

        input_final = pd.concat(
            [
                input_data[numerical_columns],
                encoded_df
            ],
            axis=1
        )


        # =================================================
        # MATCH TRAINING FEATURES
        # =================================================

        input_final = input_final.reindex(
            columns=feature_columns,
            fill_value=0
        )


        # =================================================
        # PREDICTION
        # =================================================

        prediction = float(
            model.predict(input_final)[0]
        )


        # =================================================
        # DISPLAY RESULT
        # =================================================

        st.divider()

        st.subheader(
            "💰 Predicted Mobile Price"
        )

        st.success(
            f"₹ {prediction:,.2f}"
        )


    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )