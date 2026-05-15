import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Détection de Fraude", page_icon="🔍", layout="wide")

st.title("🔍 Système de Détection de Fraude Bancaire")
st.markdown("---")

@st.cache_resource
def load_models():
    model = joblib.load('models/xgboost_optimized.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

try:
    model, scaler = load_models()
    st.success("✅ Modèle chargé")
except:
    st.error("❌ Modèle non trouvé")
    st.stop()

with st.sidebar:
    st.header("📊 Performances")
    st.metric("Meilleur modèle", "XGBoost")
    st.metric("PR-AUC", "0.8358")
    st.metric("Recall", "0.8358")

st.header("📝 Testez une transaction")

col1, col2 = st.columns(2)

with col1:
    features = []
    for i in range(29):
        val = st.number_input(f"V{i+1}", value=0.0, format="%.4f", key=f"f{i}")
        features.append(val)

    if st.button("🔍 Prédire", type="primary"):
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        proba = model.predict_proba(features_scaled)[0, 1]

        st.session_state.proba = proba
        st.session_state.fraud = proba > 0.5

with col2:
    if 'proba' in st.session_state:
        proba = st.session_state.proba
        if st.session_state.fraud:
            st.error(f"⚠️ **FRAUDE DETECTEE**")
            st.error(f"Probabilite: {proba*100:.2f}%")
        else:
            st.success(f"✅ **Transaction normale**")
            st.success(f"Probabilite: {proba*100:.2f}%")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba*100,
            title={"text": "Risque (%)"},
            gauge={'axis': {'range': [0, 100]},
                   'steps': [
                       {'range': [0, 30], 'color': "green"},
                       {'range': [30, 70], 'color': "orange"},
                       {'range': [70, 100], 'color': "red"}]}
        ))
        st.plotly_chart(fig)

st.markdown("---")
st.markdown("**Modele XGBoost optimise** | PR-AUC: 0.8358")
