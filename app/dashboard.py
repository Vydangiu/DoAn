import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Retail Profit Dashboard", layout="wide")
model = joblib.load("models/best_model.pkl")
df = pd.read_csv("data/Sample - Superstore.csv", encoding="latin-1")
page = st.sidebar.radio("Chọn trang", [
    "1. Tổng quan", "2. So sánh mô hình", "3. SHAP", "4. Phân cụm", "5. What-if"
])
if page == "1. Tổng quan":
    st.title("Tổng quan kinh doanh")
    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng Sales", f"${df['Sales'].sum():,.0f}")
    col2.metric("Tổng Profit", f"${df['Profit'].sum():,.0f}")
    col3.metric("Số đơn hàng", df["Order ID"].nunique())
    st.bar_chart(df.groupby("Category")[["Sales", "Profit"]].sum())

elif page == "2. So sánh mô hình":
    st.title("So sánh các mô hình dự báo")
    results = pd.read_csv("outputs/model_comparison.csv")
    st.dataframe(results)

