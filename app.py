import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# Load Trained Model
# -----------------------------
with open("data/best_xgboost_model.pkl", "rb") as file:
    model = pickle.load(file)

# -----------------------------
# Load OneHotEncoder
# -----------------------------
with open("data/encoder.pkl", "rb") as file:
    encoder = pickle.load(file)

# -----------------------------
# Load Feature Columns
# -----------------------------
with open("data/feature_columns.pkl", "rb") as file:
    feature_columns = pickle.load(file)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/preprocessed_mobile.csv")

df.columns = df.columns.str.strip()

df["network_gprs"] = df["network_gprs"].str.strip()
df["network_edge"] = df["network_edge"].str.strip()
df["launch_status"] = df["launch_status"].str.strip()

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="GSMArena Mobile Price Prediction",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Mobile Price Prediction")

st.write(
    "Enter the specifications below to predict the mobile price."
)

st.divider()

# ==========================
# OEM
# ==========================

oem = st.selectbox(
    "Brand",
    sorted(df["oem"].unique())
)

# ==========================
# Dynamic Model Dropdown
# ==========================

available_models = sorted(
    df[df["oem"] == oem]["model"].unique()
)

model_name = st.selectbox(
    "Model",
    available_models
)

selected_phone = df[
    (df["oem"] == oem) &
    (df["model"] == model_name)
].squeeze()

# ==========================
# Network
# ==========================

network_gprs = st.selectbox(
    "GPRS",
    ["Yes", "No"],
    index=0 if selected_phone["network_gprs"]=="Yes" else 1
)

network_edge = st.selectbox(
    "EDGE",
    ["Yes", "No"],
    index=0 if selected_phone["network_edge"]=="Yes" else 1
)

# ==========================
# Launch Status
# ==========================

launch_status_options = sorted(df["launch_status"].unique())

launch_status = st.selectbox(
    "Launch Status",
    launch_status_options,
    index=launch_status_options.index(
        selected_phone["launch_status"]
    )
)

st.divider()

st.subheader("📷 Camera & Display")

col1, col2 = st.columns(2)

with col1:

    body_weight = st.number_input(
        "Body Weight (g)",
        value=float(selected_phone["body_weight(g)"])
    )

    display_size = st.number_input(
        "Display Size (inches)",
        value=float(selected_phone["display_size(inches)"])
    )

    headphone_jack = st.selectbox(
        "Headphone Jack",
        [0, 1],
        index=int(selected_phone["headphone_jack"])
    )

    main_camera = st.number_input(
        "Main Camera (MP)",
        value=float(selected_phone["main_camera_single(MP)"])
    )

    selfie_camera = st.number_input(
        "Selfie Camera (MP)",
        value=float(selected_phone["selfie_camera_single(MP)"])
    )

    camera_led_flash = st.selectbox(
        "LED Flash",
        [0, 1],
        index=int(selected_phone["camera_led_flash"])
    )

    camera_hdr = st.selectbox(
        "HDR",
        [0, 1],
        index=int(selected_phone["camera_hdr"])
    )

    camera_panorama = st.selectbox(
        "Panorama",
        [0, 1],
        index=int(selected_phone["camera_panorama"])
    )

    camera_xenon = st.selectbox(
        "Xenon Flash",
        [0, 1],
        index=int(selected_phone["camera_xenon"])
    )

with col2:

    network_2g = st.selectbox(
        "2G",
        [0, 1],
        index=int(selected_phone["2G"])
    )

    network_3g = st.selectbox(
        "3G",
        [0, 1],
        index=int(selected_phone["3G"])
    )

    network_4g = st.selectbox(
        "4G",
        [0, 1],
        index=int(selected_phone["4G"])
    )

    network_5g = st.selectbox(
        "5G",
        [0, 1],
        index=int(selected_phone["5G"])
    )

    launch_year = st.number_input(
        "Launch Year",
        value=float(selected_phone["launch_year"])
    )

    st.write("")

    st.subheader("📱 SIM Features")

    single_sim = st.selectbox(
        "Single SIM",
        [0, 1],
        index=int(selected_phone["single_sim"])
    )

    dual_sim = st.selectbox(
        "Dual SIM",
        [0, 1],
        index=int(selected_phone["dual_sim"])
    )

    esim = st.selectbox(
        "eSIM",
        [0, 1],
        index=int(selected_phone["esim"])
    )

    nano_sim = st.selectbox(
        "Nano SIM",
        [0, 1],
        index=int(selected_phone["nano_sim"])
    )

    micro_sim = st.selectbox(
        "Micro SIM",
        [0, 1],
        index=int(selected_phone["micro_sim"])
    )

    mini_sim = st.selectbox(
        "Mini SIM",
        [0, 1],
        index=int(selected_phone["mini_sim"])
    )

st.divider()

st.subheader("🖥️ Display Features")

col3, col4 = st.columns(2)

with col3:

    amoled = st.selectbox(
        "AMOLED Display",
        [0, 1],
        index=int(selected_phone["amoled"])
    )

    oled = st.selectbox(
        "OLED Display",
        [0, 1],
        index=int(selected_phone["oled"])
    )

    ips = st.selectbox(
        "IPS Display",
        [0, 1],
        index=int(selected_phone["ips"])
    )

    tft = st.selectbox(
        "TFT Display",
        [0, 1],
        index=int(selected_phone["tft"])
    )

    resolution_width = st.number_input(
        "Resolution Width (pixels)",
        value=int(selected_phone["resolution_width"])
    )

    resolution_height = st.number_input(
        "Resolution Height (pixels)",
        value=int(selected_phone["resolution_height"])
    )

    ppi = st.number_input(
        "Pixel Density (PPI)",
        value=float(selected_phone["ppi"])
    )

    bluetooth_version = st.number_input(
        "Bluetooth Version",
        value=float(selected_phone["bluetooth_version"])
    )

with col4:

    usb_type_c = st.selectbox(
        "USB Type-C",
        [0, 1],
        index=int(selected_phone["usb_type_c"])
    )

    micro_usb = st.selectbox(
        "Micro USB",
        [0, 1],
        index=int(selected_phone["micro_usb"])
    )

    fingerprint = st.selectbox(
        "Fingerprint Sensor",
        [0, 1],
        index=int(selected_phone["fingerprint"])
    )

    gyroscope = st.selectbox(
        "Gyroscope",
        [0, 1],
        index=int(selected_phone["gyroscope"])
    )

    accelerometer = st.selectbox(
        "Accelerometer",
        [0, 1],
        index=int(selected_phone["accelerometer"])
    )

    proximity = st.selectbox(
        "Proximity Sensor",
        [0, 1],
        index=int(selected_phone["proximity"])
    )

    compass = st.selectbox(
        "Compass",
        [0, 1],
        index=int(selected_phone["compass"])
    )

    video_resolution = st.number_input(
        "Video Resolution (p)",
        value=float(selected_phone["video_resolution"])
    )

    video_fps = st.number_input(
        "Video FPS",
        value=float(selected_phone["video_fps"])
    )

st.divider()

st.subheader("🔋 Battery & Memory")

col5, col6 = st.columns(2)

with col5:

    battery_capacity = st.number_input(
        "Battery Capacity (mAh)",
        value=float(selected_phone["battery_capacity"])
    )

    removable_battery = st.selectbox(
        "Removable Battery",
        [0, 1],
        index=int(selected_phone["removable_battery"])
    )

with col6:

    storage = st.number_input(
        "Storage (GB)",
        value=float(selected_phone["Storage(GB)"])
    )

    ram = st.number_input(
        "RAM (GB)",
        value=float(selected_phone["RAM(GB)"])
    )

st.divider()

predict = st.button(
    "Predict Mobile Price",
    use_container_width=True
)

if predict:

    input_data = pd.DataFrame([{

        "oem": oem,
        "model": model_name,
        "network_gprs": network_gprs,
        "network_edge": network_edge,
        "launch_status": launch_status,
        "body_weight(g)": body_weight,
        "display_size(inches)": display_size,
        "headphone_jack": headphone_jack,
        "main_camera_single(MP)": main_camera,
        "selfie_camera_single(MP)": selfie_camera,
        "camera_led_flash": camera_led_flash,
        "camera_hdr": camera_hdr,
        "camera_panorama": camera_panorama,
        "camera_xenon": camera_xenon,
        "2G": network_2g,
        "3G": network_3g,
        "4G": network_4g,
        "5G": network_5g,
        "launch_year": launch_year,
        "single_sim": single_sim,
        "dual_sim": dual_sim,
        "esim": esim,
        "nano_sim": nano_sim,
        "micro_sim": micro_sim,
        "mini_sim": mini_sim,
        "amoled": amoled,
        "oled": oled,
        "ips": ips,
        "tft": tft,
        "resolution_width": resolution_width,
        "resolution_height": resolution_height,
        "ppi": ppi,
        "bluetooth_version": bluetooth_version,
        "usb_type_c": usb_type_c,
        "micro_usb": micro_usb,
        "fingerprint": fingerprint,
        "gyroscope": gyroscope,
        "accelerometer": accelerometer,
        "proximity": proximity,
        "compass": compass,
        "video_resolution": video_resolution,
        "video_fps": video_fps,
        "battery_capacity": battery_capacity,
        "removable_battery": removable_battery,
        "Storage(GB)": storage,
        "RAM(GB)": ram

    }])

    categorical_columns = [
        "oem",
        "model",
        "network_gprs",
        "network_edge",
        "launch_status"
    ]

    numerical_columns = [
        col for col in input_data.columns
        if col not in categorical_columns
    ]

    encoded = encoder.transform(
        input_data[categorical_columns]
    )

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded_columns = encoder.get_feature_names_out(
        categorical_columns
    )

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoded_columns,
        index=input_data.index
    )

    input_final = pd.concat(
        [
            input_data[numerical_columns].reset_index(drop=True),
            encoded_df
        ],
        axis=1
    )

    input_final = input_final.reindex(
        columns=feature_columns,
        fill_value=0
    )

    try:

        prediction = float(model.predict(input_final)[0])

        st.divider()

        st.subheader("💰 Predicted Mobile Price")

        st.success(f"₹ {prediction:,.2f}")

    except Exception as e:

        st.error(f"Prediction Error: {e}")