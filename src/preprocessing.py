import pandas as pd
import numpy as np
import re

df=pd.read_csv("data/gsm.csv",low_memory=False)

drop_cols = [
    "main_camera",
    "main_camera_dual_or_triple",
    "selfie_camera_triple",
    "main_camera_five",
    "main_camera_v1",
    "selfie_camera_dual",
    "network_5g_bands",
    "main_camera_quad",
    "main_camera_triple",
    "features_languages",
    "features_clock",
    "features_alarm",
    "tests_performance",
    "tests_camera",
    "tests_loudspeaker",
    "tests_audio_quality",
    "tests_battery_life",
    "tests_display",
    "body",
    "body_build",
    "memory",
    "camera",
    "comms_nfc",
    "battery_charging",
    "selfie_camera_features",
    "selfie_camera_video",
    "misc_models",
    "comms_infrared_port",
    "body_keyboard",
    "battery_music_play"
]

df=df.drop(columns=drop_cols)


# fill missing values based on the percentage of missing values in each column
review_columns = []

missing_percent = (df.isnull().sum() / len(df)) * 100

for col in df.columns:

    miss = missing_percent[col]

    if miss > 60:
        df = df.drop(columns=col)

    elif miss < 20:

        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    else:
        review_columns.append(col)


df=df.drop(columns="features")
df=df.drop(columns="network_3g_bands")
df=df.drop(columns="network_speed")
df=df.drop(columns="platform_os")
df=df.drop(columns="platform_chipset")
df=df.drop(columns="platform_cpu")
df=df.drop(columns="platform_gpu")



# Convert VGA to 0.3 MP
df["main_camera_single"] = (
    df["main_camera_single"]
    .str.replace(r"^VGA", "0.3 MP", regex=True)
)

# Extract only MP values
df["main_camera_single"] = (
    df["main_camera_single"]
    .str.extract(r'(\d+\.?\d*)\s*MP')[0]
    .astype(float)
)

# Rename column
df.rename(
    columns={"main_camera_single": "main_camera_single(MP)"},
    inplace=True
)

df=df.rename(columns={"misc_price": "price(INR)"})


EUR_TO_INR = 109.84
USD_TO_INR = 95.22
GBP_TO_INR = 128

def convert_to_inr(price):
    if pd.isna(price):
        return np.nan

    price = str(price)

    number = re.search(r'[\d,.]+', price)
    if not number:
        return np.nan

    value = float(number.group().replace(",", ""))

    if "EUR" in price:
        return value * EUR_TO_INR
    elif "USD" in price or "$" in price:
        return value * USD_TO_INR
    elif "GBP" in price or "£" in price:
        return value * GBP_TO_INR
    elif "INR" in price or "₹" in price:
        return value
    else:
        return value

df["price(INR)"] = df["price(INR)"].apply(convert_to_inr)

# there are some values <1000 so remove them
df = df[df["price(INR)"] >= 1000]

# fetching important features from main_camera_features
df["camera_led_flash"] = df["main_camera_features"].str.contains("LED flash", case=False, na=False).astype(int)
df["camera_hdr"] = df["main_camera_features"].str.contains("HDR", case=False, na=False).astype(int)
df["camera_panorama"] = df["main_camera_features"].str.contains("panorama", case=False, na=False).astype(int)
df["camera_xenon"] = df["main_camera_features"].str.contains("xenon", case=False, na=False).astype(int)

df=df.drop(columns="main_camera_features")

# replace manuall of this type of values
df["selfie_camera_single"] = df["selfie_camera_single"].replace({
    "VGA/ 1.3 MP, Sprint": "1.3 MP",
    "VGA/ 2 MP, GT-I9060I": "2 MP",
    "VGA/ 1 MP, market dependant": "1 MP"
})


# VGA=0.3MP
df["selfie_camera_single"] = df["selfie_camera_single"].replace("VGA", "0.3 MP")

# extract MP value
df["selfie_camera_single"] = (
    df["selfie_camera_single"]
    .str.extract(r'(\d+\.?\d*)')[0]
    .astype(float)
)

#rename 
df.rename(
    columns={"selfie_camera_single": "selfie_camera_single(MP)"},
    inplace=True
)

# fill missing values
df["selfie_camera_single(MP)"] = df["selfie_camera_single(MP)"].fillna(
    df["selfie_camera_single(MP)"].median()
)


df=df.drop(columns="battery_talk_time")
df=df.drop(columns="battery_stand.by")

df["2G"] = df["network_technology"].str.contains("GSM|CDMA", case=False, na=False).astype(int)
df["3G"] = df["network_technology"].str.contains("HSPA|UMTS|EVDO", case=False, na=False).astype(int)
df["4G"] = df["network_technology"].str.contains("LTE", case=False, na=False).astype(int)
df["5G"] = df["network_technology"].str.contains("5G", case=False, na=False).astype(int)

df=df.drop(columns="network_technology")
df=df.drop(columns=["network_2g_bands"])

df["launch_year"] = (
    df["launch_announced"]
    .str.extract(r'(\d{4})')[0]
    .astype(float)
)
df=df.drop(columns="launch_announced")

df["body_weight"] = (
    df["body_weight"]
    .str.extract(r'(\d+\.?\d*)')[0]
    .astype(float)
)
df.rename(columns={"body_weight": "body_weight(g)"}, inplace=True)
df["body_weight(g)"] = df["body_weight(g)"].fillna(
    df["body_weight(g)"].median()
)

df=df.drop(columns="body_dimensions")

df["single_sim"] = df["body_sim"].str.contains("Single", case=False, na=False).astype(int)
df["dual_sim"] = df["body_sim"].str.contains("Dual", case=False, na=False).astype(int)
df["esim"] = df["body_sim"].str.contains("eSIM", case=False, na=False).astype(int)
df["nano_sim"] = df["body_sim"].str.contains("Nano", case=False, na=False).astype(int)
df["micro_sim"] = df["body_sim"].str.contains("Micro", case=False, na=False).astype(int)
df["mini_sim"] = df["body_sim"].str.contains("Mini", case=False, na=False).astype(int)
df=df.drop(columns="body_sim")

df=df.drop(
    columns=[
        "sound_loudspeaker",
        "comms_wlan",
        "comms_gps",
        "comms_radio",
        "memory_card_slot"
    ]
)

df["amoled"] = df["display_type"].str.contains("AMOLED",case=False,na=False).astype(int)
df["oled"] = df["display_type"].str.contains("OLED",case=False,na=False).astype(int)
df["ips"] = df["display_type"].str.contains("IPS",case=False,na=False).astype(int)
df["tft"] = df["display_type"].str.contains("TFT",case=False,na=False).astype(int)

df=df.drop(columns="display_type")

# extract inches
df["display_size"] = (
    df["display_size"]
    .str.extract(r'(\d+\.?\d*)\s*inches')[0]
    .astype(float)
)

df.rename(columns={"display_size":"display_size(inches)"}, inplace=True)

# ectract width and hight
df[["resolution_width","resolution_height"]] = (
    df["display_resolution"]
    .str.extract(r'(\d+)\s*x\s*(\d+)')
    .astype(float)
)
# extract ppi
df["ppi"] = (
    df["display_resolution"]
    .str.extract(r'~(\d+)')[0]
    .astype(float)
)
df=df.drop(columns="display_resolution")

df["sound_3.5mm_jack"] = (
    df["sound_3.5mm_jack"]
    .fillna("No")
    .eq("Yes")
    .astype(int)
)
df.rename(columns={"sound_3.5mm_jack": "headphone_jack"}, inplace=True)

df["bluetooth_version"] = (
    df["comms_bluetooth"]
    .str.extract(r'(\d+\.?\d*)')[0]
    .astype(float)
)
df["bluetooth_version"] = df["bluetooth_version"].fillna(
    df["bluetooth_version"].median()
)
df=df.drop(columns="comms_bluetooth")

df["usb_type_c"] = df["comms_usb"].str.contains(
    "Type-C", case=False, na=False
).astype(int)
df["micro_usb"] = df["comms_usb"].str.contains(
    "microUSB", case=False, na=False
).astype(int)
df=df.drop(columns="comms_usb")

df["fingerprint"] = df["features_sensors"].str.contains("Fingerprint", case=False, na=False).astype(int)
df["gyroscope"] = df["features_sensors"].str.contains("gyro", case=False, na=False).astype(int)
df["accelerometer"] = df["features_sensors"].str.contains("Accelerometer", case=False, na=False).astype(int)
df["proximity"] = df["features_sensors"].str.contains("proximity", case=False, na=False).astype(int)
df["compass"] = df["features_sensors"].str.contains("compass", case=False, na=False).astype(int)
df=df.drop(columns="features_sensors")

df=df.drop(columns="misc_colors")

df["video_resolution"] = (
    df["main_camera_video"]
    .str.extract(r'(\d{3,4})p')[0]
    .astype(float)
)
df["video_fps"] = (
    df["main_camera_video"]
    .str.extract(r'@(\d+)fps')[0]
    .astype(float)
)
df=df.drop(columns="main_camera_video")

df["battery_capacity"] = (
    df["battery"]
    .str.extract(r'(\d+)\s*mAh')[0]
    .astype(float)
)
df["removable_battery"] = (
    df["battery"]
    .str.contains("Removable", case=False, na=False)
    .astype(int)
)
df=df.drop(columns="battery")

          

# Storage
df["Storage(GB)"] = (
    df["memory_internal"]
    .str.extract(r'(\d+\.?\d*)\s*(TB|GB|MB)', expand=True)
    .apply(
        lambda x: float(x[0]) * 1024 if x[1] == "TB"
        else float(x[0]) if x[1] == "GB"
        else float(x[0]) / 1024,
        axis=1
    )
)

# RAM
df["RAM(GB)"] = (
    df["memory_internal"]
    .str.extract(r'(\d+\.?\d*)\s*(TB|GB|MB)\s*RAM', expand=True)
    .apply(
        lambda x: float(x[0]) * 1024 if x[1] == "TB"
        else float(x[0]) if x[1] == "GB"
        else float(x[0]) / 1024,
        axis=1
    )
)

# Fill missing values
df["Storage(GB)"] = df["Storage(GB)"].fillna(df["Storage(GB)"].median())
df["RAM(GB)"] = df["RAM(GB)"].fillna(df["RAM(GB)"].median())

# Drop original column
df=df.drop(columns="memory_internal")

df["main_camera_single(MP)"] = df["main_camera_single(MP)"].fillna(
    df["main_camera_single(MP)"].median()
)

# Fill missing values with median
df["display_size(inches)"] = df["display_size(inches)"].fillna(df["display_size(inches)"].median())

df["launch_year"] = df["launch_year"].fillna(df["launch_year"].median())

df["resolution_width"] = df["resolution_width"].fillna(df["resolution_width"].median())

df["resolution_height"] = df["resolution_height"].fillna(df["resolution_height"].median())

df["ppi"] = df["ppi"].fillna(df["ppi"].median())

df["battery_capacity"] = df["battery_capacity"].fillna(df["battery_capacity"].median())

df["video_resolution"] = df["video_resolution"].fillna(
    df["video_resolution"].median()
)

df["video_fps"] = df["video_fps"].fillna(
    df["video_fps"].median()
)

df=df.drop_duplicates()

df.to_csv("data/preprocessed_mobile.csv", index=False)