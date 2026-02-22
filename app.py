import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp


st.set_page_config(page_title=" Churn Prediction and MLOps", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load("./models/xgb_churn_model.pkl")
    explainer = joblib.load("./models/shap_explainer.pkl")
    reference_data = pd.read_csv("./data/reference_data.csv")
    return model, explainer, reference_data

model, explainer, reference_data = load_assets()

st.title("Customer Churn & MLOps Intelligence System")


tab1, tab2, tab3 = st.tabs(["Individual Customer Analysis", "MLOps Data Drift", "Business ROI Simulator"])

with tab1:
    st.header("Individual Customer Analysis")
    st.markdown("Query a customer to view their churn probability and the driving factors behind it.")

    user_idx=st.number_input("Select User Index from Validation Set:",min_value=0,max_value=len(reference_data)-1, value=0)
    user_features=reference_data.iloc[[user_idx]]

    churn_prob=model.predict_proba(user_features)[0,1]
    st.metric(label="Predicted Churn Probability", value=f"{churn_prob:.2%}")

    if st.button("Generate SHAP Explanation"):
        shap_values=explainer(user_features)
        fig,ax=plt.subplots(figsize=(10,5))
        shap.plots.waterfall(shap_values[0],show=False)
        st.pyplot(fig)

with tab2:
    st.header("MLOps: Continuous Data Drift Detection")
    st.markdown("Uses the Kolmogorov-Smirnov (K-S) test to detect continuous feature drift.")

    feature_to_monitor=st.selectbox("Select Feature",['avg_daily_seconds', 'cumulative_revenue', 'total_unique_songs'])

    drift_severity = st.slider("Simulate Drift Severity (Noise Multiplier):", 0.0, 1.0, 0.0, step=0.05)

    np.random.seed(42)
    noise = np.random.normal(0, reference_data[feature_to_monitor].std() * drift_severity, len(reference_data))
    prod_data = reference_data[feature_to_monitor] + noise
    prod_data[reference_data[feature_to_monitor] == 0] = 0

    stat,p_value=ks_2samp(reference_data[feature_to_monitor],prod_data)

    col1,col2=st.columns(2)
    col1.metric("K-S Statistic (D)", f"{stat:.4f}")
    col2.metric("P-Value", f"{p_value:.4f}")

    if p_value < 0.05:
        st.error(f"⚠️ Data Drift Detected in '{feature_to_monitor}'! P-value is below 0.05 threshold.")
    else:
        st.success("Feature distribution is stable.")

with tab3:
    st.header("Business Strategy: Intervetion ROI Simulation")
    st.markdown("Simulate the financial impact of discounting highly at-rise users")

    col1,col2=st.columns(2)
    with col1:
        discount_cost=st.slider("Cost per Intervention ($)",1,50,10)
        ltv=st.slider("Customer Lifetime Value ($)",50,500,150)
    with col2:
        success_rate=st.slider("Intervention Success Rate (%)",1,50,15) /100.0
        risk_threshold=st.slider("Target Churn Risk Threshold (%)",50,99,75) /100.0

    total_customers = 10000
    sim_probs = model.predict_proba(reference_data)[:, 1]

    pct_targeted = np.mean(sim_probs >= risk_threshold)
    targeted_users = int(total_customers * pct_targeted)
    true_positives = int(targeted_users * 0.85) 
    
    total_cost = targeted_users * discount_cost
    retained_users = true_positives * success_rate
    gross_retention_value = retained_users * ltv
    net_roi = (gross_retention_value - total_cost) / total_cost if total_cost > 0 else 0
        
    st.write("---")
    res_col1, res_col2, res_col3, res_col4 = st.columns(4)
    res_col1.metric("Users Targeted", f"{targeted_users:,}")
    res_col2.metric("Intervention Cost", f"${total_cost:,.2f}")
    res_col3.metric("Retention Value", f"${gross_retention_value:,.2f}")
    res_col4.metric("Simulated Campaign ROI", f"{net_roi:.2f}x")


    