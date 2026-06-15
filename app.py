import streamlit as st
import pandas as pd
import pydeck as pdk

from usgs_fetcher import fetch_recent_earthquakes
from predictor import predict_alert, predict_single

st.set_page_config(
    page_title="Earthquake Risk Predictor",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Earthquake Risk Prediction System")
st.caption("Live seismic data from USGS · Risk classification using Random Forest (92.86% accuracy)")

st.divider()

# SIDEBAR
with st.sidebar:
    st.header("⚙️ Settings")

    days = st.slider("Fetch earthquakes from last N days", 1, 30, 7)
    min_mag = st.slider("Minimum Magnitude", 5.0, 8.0, 6.5, step=0.1)

    fetch_btn = st.button("🔄 Fetch Live Data", use_container_width=True)

    st.divider()
    st.markdown("**Data Source:** [USGS Earthquake Hazards](https://earthquake.usgs.gov)")

# ALERT COLOR MAP
ALERT_COLORS = {
    "green":  [46, 204, 113, 180],
    "yellow": [241, 196, 15, 180],
    "orange": [230, 126, 34, 180],
    "red":    [231, 76, 60, 180]
}

ALERT_EMOJI = {
    "green":  "🟢",
    "yellow": "🟡",
    "orange": "🟠",
    "red":    "🔴"
}

# LIVE FEED TAB & MANUAL TAB

tab1, tab2 = st.tabs(["🌐 Live Earthquake Feed", "🔢 Manual Prediction"])


# TAB 1 — LIVE FEED
with tab1:

    if fetch_btn or "eq_data" not in st.session_state:
        with st.spinner("Fetching live earthquake data from USGS..."):
            try:
                df = fetch_recent_earthquakes(days=days, min_magnitude=min_mag)

                if df.empty:
                    st.warning("No earthquakes found for the selected filters.")
                    st.stop()

                df = predict_alert(df)
                st.session_state["eq_data"] = df

            except Exception as e:
                st.error(f"❌ Failed to fetch data: {e}")
                st.stop()

    df = st.session_state.get("eq_data", pd.DataFrame())

    if df.empty:
        st.info("Click **Fetch Live Data** in the sidebar to load earthquakes.")
        st.stop()

    # Summary metrics
    st.subheader("📊 Summary")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Events", len(df))
    m2.metric("🔴 Red Alerts",    len(df[df["predicted_alert"] == "red"]))
    m3.metric("🟠 Orange Alerts", len(df[df["predicted_alert"] == "orange"]))
    m4.metric("🟡 Yellow Alerts", len(df[df["predicted_alert"] == "yellow"]))
    m5.metric("🟢 Green Alerts",  len(df[df["predicted_alert"] == "green"]))

    st.divider()

    # Map
    st.subheader("🗺️ Earthquake Map")
    st.caption("Dot size = magnitude · Color = predicted risk level")

    map_df = df.copy()
    map_df["color"] = map_df["predicted_alert"].map(ALERT_COLORS)
    map_df["radius"] = map_df["magnitude"] * 30000

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position='[longitude, latitude]',
        get_color="color",
        get_radius="radius",
        pickable=True,
        opacity=0.8
    )

    view_state = pdk.ViewState(
        latitude=map_df["latitude"].mean(),
        longitude=map_df["longitude"].mean(),
        zoom=1,
        pitch=0
    )

    tooltip = {
        "html": "<b>{place}</b><br/>Magnitude: {magnitude}<br/>Depth: {depth} km<br/>Alert: {predicted_alert}<br/>Confidence: {confidence}%",
        "style": {"backgroundColor": "steelblue", "color": "white"}
    }

    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip
    ))

    st.divider()

    # Event Table
    st.subheader("📋 Event Log")

    display_df = df[[
        "time", "place", "magnitude", "depth",
        "predicted_alert", "confidence", "url"
    ]].copy()

    display_df["predicted_alert"] = display_df["predicted_alert"].apply(
        lambda x: f"{ALERT_EMOJI.get(x, '')} {x.upper()}"
    )

    st.dataframe(
        display_df.rename(columns={
            "time": "Time (UTC)",
            "place": "Location",
            "magnitude": "Magnitude",
            "depth": "Depth (km)",
            "predicted_alert": "Risk Level",
            "confidence": "Confidence (%)",
            "url": "USGS Link"
        }),
        use_container_width=True,
        hide_index=True
    )


# TAB 2 — MANUAL PREDICTION
with tab2:
    st.subheader("🔢 Manual Earthquake Risk Prediction")
    st.caption("Enter earthquake parameters to predict the alert level")

    col1, col2 = st.columns(2)

    with col1:
        magnitude = st.number_input("Magnitude", min_value=0.0, max_value=10.0, value=6.5, step=0.1)
        depth     = st.number_input("Depth (km)", min_value=0.0, max_value=700.0, value=20.0)
        cdi       = st.number_input("CDI (Community Internet Intensity)", min_value=0.0, max_value=9.0, value=6.0, step=0.1)

    with col2:
        mmi = st.number_input("MMI (Modified Mercalli Intensity)", min_value=0.0, max_value=9.0, value=6.0, step=0.1)
        sig = st.number_input("Significance Score", min_value=-200.0, max_value=200.0, value=0.0)

    predict_btn = st.button("🔍 Predict Risk Level", use_container_width=True)

    if predict_btn:
        result = predict_single(magnitude, depth, cdi, mmi, sig)
        alert  = result["predicted_alert"]
        conf   = result["confidence"]

        st.divider()

        emoji = ALERT_EMOJI.get(alert, "")
        color_map = {
            "green":  "success",
            "yellow": "warning",
            "orange": "warning",
            "red":    "error"
        }

        getattr(st, color_map.get(alert, "info"))(
            f"{emoji} **Predicted Alert Level: {alert.upper()}** — Confidence: {conf}%"
        )

        st.markdown("### What this means:")
        meanings = {
            "green":  "Low risk. Earthquake is unlikely to cause significant damage.",
            "yellow": "Moderate risk. Minor damage possible in affected areas.",
            "orange": "High risk. Significant damage expected. Emergency services should be on alert.",
            "red":    "Extreme risk. Major damage expected. Immediate emergency response required."
        }
        st.info(meanings.get(alert, ""))