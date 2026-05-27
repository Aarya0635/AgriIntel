import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib
import requests

API_KEY = "6328fccb0774cd02642e12d859b4188d"

def get_weather(city):

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

    response = requests.get(url)

    data = response.json()

    if data["cod"] != 200:
        return None

    temperature = data["main"]["temp"]

    humidity = data["main"]["humidity"]

    return temperature, humidity

matplotlib.use("Agg")

# Load models
model = joblib.load("crop_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

import base64

def get_base64_image(image_path):
    with open(image_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

bg_image = get_base64_image("abc.jpg")

# Page config
st.set_page_config(
    page_title="AgriIntel: Smart Agriculture Intelligence Platform",
    page_icon="🌾",
    layout="wide"
)

# Custom CSS
st.markdown(f"""
<style>

.stApp {{
    background-image: url("data:image/jpg;base64,{bg_image}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

.stApp::before {{
    content: "";
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background: rgba(0, 20, 0, 0.35);
    z-index: 0;
}}

.block-container {{
    position: relative;
    z-index: 1;
    background: rgba(255, 255, 255, 0.75);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    backdrop-filter: blur(1px);
}}

[data-testid="stSidebar"] {{
    background: rgba(232, 245, 233, 0.92) !important;
    backdrop-filter: blur(6px);
}}

h1 {{
    color: #2E7D32;
    text-align: center;
    font-size: 42px;
}}

h3 {{
    color: #388E3C;
}}

.stButton>button {{
    background-color: #43A047;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}}

.stButton>button:hover {{
    background-color: #2E7D32;
    color: white;
}}

.prediction-box {{
    padding: 28px;
    border-radius: 14px;
    background-color: #E8F5E9;
    border: 2px solid #66BB6A;
    text-align: center;
    font-size: 26px;
    font-weight: bold;
    color: #1B5E20;
    margin-bottom: 16px;
}}

.crop-tip {{
    padding: 14px 18px;
    border-radius: 10px;
    background-color: #F1F8E9;
    border-left: 4px solid #8BC34A;
    font-size: 15px;
    color: #33691E;
    margin-top: 10px;
}}

.runner-up-box {{
    padding: 12px 16px;
    border-radius: 10px;
    background-color: #F9FBE7;
    border: 1px solid #C5E1A5;
    margin-top: 8px;
    font-size: 15px;
    color: #558B2F;
}}

.sidebar-section {{
    font-size: 13px;
    font-weight: bold;
    color: #2E7D32;
    margin-top: 12px;
    margin-bottom: 2px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}

.footer {{
    text-align: center;
    color: gray;
    padding-top: 30px;
    font-size: 16px;
}}


.stPlotlyChart, [data-testid="stImage"], canvas {{
    background: transparent !important;
}}

</style>
""", unsafe_allow_html=True)


# ── Crop metadata ──────────────────────────────────────────────────────────────
CROP_EMOJI = {
    "rice": "🍚", "maize": "🌽", "chickpea": "🫘", "kidneybeans": "🫘",
    "pigeonpeas": "🌿", "mothbeans": "🌿", "mungbean": "🌿",
    "blackgram": "🌿", "lentil": "🫘", "pomegranate": "🍎",
    "banana": "🍌", "mango": "🥭", "grapes": "🍇", "watermelon": "🍉",
    "muskmelon": "🍈", "apple": "🍎", "orange": "🍊", "papaya": "🧡",
    "coconut": "🥥", "cotton": "🌸", "jute": "🌾", "coffee": "☕",
}

CROP_TIPS = {
    "rice":        "Thrives in high humidity and waterlogged soils. Ideal pH: 5.5–6.5.",
    "maize":       "Prefers warm temperatures and well-drained loamy soil. pH: 5.8–7.0.",
    "chickpea":    "Drought-tolerant; grows well in dry, cool conditions. pH: 6.0–7.0.",
    "kidneybeans": "Needs moderate rainfall and fertile, well-drained soil. pH: 6.0–7.5.",
    "pigeonpeas":  "Heat and drought tolerant; great for tropical regions. pH: 5.0–7.0.",
    "mothbeans":   "Highly drought-resistant; suited for arid and semi-arid regions.",
    "mungbean":    "Fast-growing; prefers sandy loam soil and warm weather.",
    "blackgram":   "Grows well in tropical/subtropical climates with moderate rain.",
    "lentil":      "Best in cool, dry conditions with well-drained loam. pH: 6.0–8.0.",
    "pomegranate": "Tolerates drought; prefers semi-arid climate. pH: 5.5–7.2.",
    "banana":      "Needs warm, humid climate and high rainfall. pH: 5.5–6.5.",
    "mango":       "Thrives in tropical dry seasons; well-drained deep soil. pH: 5.5–7.5.",
    "grapes":      "Prefers hot, dry summers and well-drained sandy loam. pH: 5.5–6.5.",
    "watermelon":  "Needs hot weather, plenty of sun, and sandy loam soil.",
    "muskmelon":   "Requires warm temperatures and low humidity during fruiting.",
    "apple":       "Cool climate with well-defined seasons; pH 5.5–6.5.",
    "orange":      "Grows in subtropical climates; slightly acidic soil preferred.",
    "papaya":      "Warm climate, well-drained soil; very sensitive to waterlogging.",
    "coconut":     "Tropical coastal crop; thrives in sandy soil with high humidity.",
    "cotton":      "Requires hot, dry weather and deep fertile soil. pH: 6.0–8.0.",
    "jute":        "Needs hot, humid climate with abundant rainfall. pH: 6.0–7.0.",
    "coffee":      "Grows in tropical highlands with moderate, well-distributed rainfall.",
}

# ── Title ──────────────────────────────────────────────────────────────────────
st.title("🌾 AgriIntel: Smart Agriculture Intelligence Platform")
st.markdown("#### Empowering Farmers with AI-Driven Crop Intelligence")

with st.expander("ℹ️ About this app"):
    st.write("""
    AgriIntel uses a **Random Forest** model trained on the Kaggle Crop Recommendation dataset
    to predict the most suitable crop for your soil and climate conditions.

    **Inputs used:** Soil Nutrients (N, P, K), pH, Temperature, Humidity, Rainfall
    **Output:** Top crop recommendation with confidence score and runner-up options
    """)

st.markdown("---")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("🌿 Enter Soil & Weather Details")

st.sidebar.markdown('<p class="sidebar-section">🧪 Soil Nutrients</p>', unsafe_allow_html=True)
N           = st.sidebar.slider("Nitrogen (N)",    0,   140, 90)
P           = st.sidebar.slider("Phosphorus (P)",  0,   145, 42)
K           = st.sidebar.slider("Potassium (K)",   0,   205, 43)
ph          = st.sidebar.slider("pH Value",        0.0, 14.0, 6.5)

st.sidebar.header("🌍 Location")

city = st.sidebar.text_input(
    "Enter City Name",
    "Nagpur"
)
weather = get_weather(city)

if weather:

    auto_temp, auto_humidity = weather

    st.sidebar.success(
        f"Live weather loaded for {city}"
    )

else:

    auto_temp = 20.5
    auto_humidity = 80.0

    st.sidebar.warning(
        "Could not fetch weather data"
    )
st.sidebar.markdown('<p class="sidebar-section">🌤️ Weather Conditions</p>', unsafe_allow_html=True)
temperature = st.sidebar.slider(
    "Temperature (°C)",
    0.0,
    50.0,
    float(auto_temp)
)

humidity = st.sidebar.slider(
    "Humidity (%)",
    0.0,
    100.0,
    float(auto_humidity)
)
rainfall    = st.sidebar.slider("Rainfall (mm)",    0.0, 300.0, 200.0)

st.sidebar.markdown("---")
predict_clicked = st.sidebar.button("🔍 Predict Crop")

# ── Feature Importance Chart ───────────────────────────────────────────────────
col1, col2 = st.columns([1.05, 1])

# =========================
# FEATURE IMPORTANCE
# =========================

with col1:

    st.subheader("📊 Feature Importance")

    features = [
        "Nitrogen",
        "Phosphorus",
        "Potassium",
        "Temperature",
        "Humidity",
        "pH",
        "Rainfall"
    ]

    importance = model.feature_importances_

    sorted_idx = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(7,4))

    ax.barh(
        [features[i] for i in sorted_idx],
        importance[sorted_idx],
        color="#66BB6A"
    )

    ax.set_xlabel("Importance")

    ax.set_facecolor("none")

    fig.patch.set_alpha(0)

    st.pyplot(fig)

    # Soil health indicator

    nutrient_score = (N + P + K) / 3

    if nutrient_score > 80:
        health = "🟢 Excellent"
    elif nutrient_score > 50:
        health = "🟡 Moderate"
    else:
        health = "🔴 Poor"

    st.markdown(f"""
    <div class="info-card">
    <h4>🌱 Soil Health Status</h4>
    <b>{health}</b>
    </div>
    """, unsafe_allow_html=True)


# ── Prediction Panel ───────────────────────────────────────────────────────────
with col2:
    st.subheader("🤖 AI Prediction")

    if predict_clicked:
        input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
           columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
        input_scaled = scaler.transform(input_data)
        
        probabilities = model.predict_proba(input_data)[0]
        top3_idx      = np.argsort(probabilities)[::-1][:3]
        top3_crops    = encoder.inverse_transform(top3_idx)
        top3_probs    = probabilities[top3_idx]

        best_crop  = top3_crops[0]
        confidence = top3_probs[0] * 100
        emoji      = CROP_EMOJI.get(best_crop.lower(), "🌾")
        tip        = CROP_TIPS.get(best_crop.lower(), "A great choice for your soil and climate conditions.")

        # Main result card
        st.markdown(
            f"""
            <div class="prediction-box">
                {emoji} Recommended Crop<br><br>
                <span style="font-size:34px;">{best_crop.upper()}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Confidence bar
        st.markdown(f"**📈 Confidence Score: {confidence:.1f}%**")
        st.progress(int(confidence))

        # Crop tip
        st.markdown(
            f'<div 💡 <b>Why this crop?</b><br><br>✔ Weather conditions are suitable<br>✔ Soil nutrients align with crop needs<br>✔ Humidity and rainfall support healthy growth<br><br><b>Insight:</b> {tip}</div>',
            unsafe_allow_html=True
        )

        # Runner-up crops
        st.markdown("**🥈 Other Suitable Crops:**")
        for crop, prob in zip(top3_crops[1:], top3_probs[1:]):
            runner_emoji = CROP_EMOJI.get(crop.lower(), "🌾")
            st.markdown(
                f'<div class="runner-up-box">{runner_emoji} <b>{crop.title()}</b> — {prob*100:.1f}% confidence</div>',
                unsafe_allow_html=True
            )
    else:
        st.info("👈 Set your soil & weather values in the sidebar, then click **Predict Crop**.")

# ── Dataset Preview ────────────────────────────────────────────────────────────
st.markdown("---")
if st.checkbox("📂 Show Dataset Preview"):
    df = pd.read_csv("Crop_recommendation.csv")
    st.dataframe(df.head(10), width='stretch')
# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
      <b>"Predict. Optimize. Grow."</b> <br><br>
    Built with ❤️ using Random Forest &amp; Streamlit &nbsp;|&nbsp; <b>Aarya Gaikwad</b>
</div>
""", unsafe_allow_html=True)