import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD BUNDLE
# =========================
BUNDLE_PATH = "delivery_time_model_bundle.pkl"
bundle = joblib.load(BUNDLE_PATH)

model = bundle["model"]
scaler = bundle["scaler"]
ohe = bundle["ohe"]
ohe_cols = bundle["ohe_cols"]
feature_columns = bundle["feature_columns"]

road_traffic_mapping = bundle["road_traffic_mapping"]
city_mapping = bundle["city_mapping"]
vehicle_mapping = bundle["vehicle_mapping"]


# =========================
# HELPERS
# =========================
def safe_map(series: pd.Series, mapping: dict, default_value: float = 1.0) -> pd.Series:
    """Map category -> number; unknown/NaN -> default."""
    mapped = series.map(mapping)
    return mapped.fillna(default_value)

def preprocess_input(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess sesuai bundle:
    - ordinal mapping: Road_traffic_density, City, Type_of_vehicle
    - OHE: ohe_cols
    - reindex ke feature_columns (19 kolom final)
    - scaling
    """
    df = df_raw.copy()

    # Ordinal mapping (sesuai training kamu)
    df["Road_traffic_density"] = safe_map(df["Road_traffic_density"], road_traffic_mapping, default_value=1.0)
    df["City"] = safe_map(df["City"], city_mapping, default_value=1.0)
    df["Type_of_vehicle"] = safe_map(df["Type_of_vehicle"], vehicle_mapping, default_value=1.0)

    # OneHot Encoding (sesuai encoder yang disimpan)
    X_ohe = ohe.transform(df[ohe_cols])
    ohe_feature_names = ohe.get_feature_names_out(ohe_cols)
    X_ohe_df = pd.DataFrame(X_ohe, columns=ohe_feature_names, index=df.index)

    # Gabungkan dan samakan kolom
    X_final = pd.concat([df.drop(columns=ohe_cols), X_ohe_df], axis=1)
    X_final = X_final.reindex(columns=feature_columns, fill_value=0)

    # Scaling
    X_scaled = scaler.transform(X_final)
    X_ready = pd.DataFrame(X_scaled, columns=feature_columns)

    return X_ready


# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Delivery Time Prediction", layout="wide")

st.title("🚚 Delivery Time Prediction App")
st.write("Predict delivery time using trained ML model")

# Layout input 2 kolom
col1, col2 = st.columns(2)

with col1:
    st.subheader("Courier & Order")

    Delivery_person_Age = st.number_input("Delivery Person Age", min_value=18, max_value=70, value=25, step=1)
    Delivery_person_Ratings = st.number_input("Delivery Person Ratings", min_value=0.0, max_value=5.0, value=4.5, step=0.1)

    Vehicle_condition = st.slider("Vehicle Condition (1-5)", min_value=1, max_value=5, value=3)
    multiple_deliveries = st.slider("Multiple Deliveries", min_value=0, max_value=5, value=0)

    Prep_time = st.number_input("Prep Time (minutes)", min_value=0, max_value=120, value=15, step=1)
    Order_hour = st.slider("Order Hour", min_value=0, max_value=23, value=19)

    Distance_Location = st.number_input("Distance Location (km)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)

with col2:
    st.subheader("Environment")

    Road_traffic_density = st.selectbox("Road Traffic Density", ["Low", "Medium", "High", "Jam"])
    City = st.selectbox("City", ["Urban", "Semi-Urban", "Metropolitian"])
    Type_of_vehicle = st.selectbox("Type of Vehicle", ["bicycle", "electric_scooter", "scooter", "motorcycle"])

    # Batasi ke kategori yang kamu pakai di fitur final agar konsisten
    Weather_conditions = st.selectbox("Weather Conditions", ["Sunny", "Fog", "Windy", "Stormy", "Sandstorms"])
    Type_of_order = st.selectbox("Type of Order", ["Snack", "Meal", "Drinks"])
    Festival = st.selectbox("Festival", ["Yes", "No"])

st.markdown("---")

if st.button("Predict Delivery Time", type="primary"):

    input_df = pd.DataFrame([{
        "Delivery_person_Age": Delivery_person_Age,
        "Delivery_person_Ratings": Delivery_person_Ratings,
        "Road_traffic_density": Road_traffic_density,
        "Vehicle_condition": Vehicle_condition,
        "Type_of_vehicle": Type_of_vehicle,
        "multiple_deliveries": multiple_deliveries,
        "City": City,
        "Distance_Location": Distance_Location,
        "Prep_time": Prep_time,
        "Order_hour": Order_hour,
        "Weather_conditions": Weather_conditions,
        "Type_of_order": Type_of_order,
        "Festival": Festival,
    }])

    try:
        X_ready = preprocess_input(input_df)
        pred = model.predict(X_ready)[0]
        st.success(f"⏱ Estimated Delivery Time: {pred:.2f} minutes")
    except Exception as e:
        st.error("Prediction failed. Please check bundle compatibility and input categories.")
        st.exception(e)