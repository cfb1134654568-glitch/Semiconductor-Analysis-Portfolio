
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties

# --- Page Configuration ---
st.set_page_config(
    page_title="半导体良率分析报告",
    page_icon="📊",
    layout="wide"
)

# --- Font Configuration (Robust Method) ---
# Directly specify the path to a known Chinese font file
FONT_PATH = r'C:\Windows\Fonts\msyh.ttc' # Path to Microsoft YaHei
if os.path.exists(FONT_PATH):
    zh_font = FontProperties(fname=FONT_PATH)
else:
    # Fallback if the specific font is not found
    plt.rcParams['font.sans-serif'] = ['SimHei']
    zh_font = None
plt.rcParams['axes.unicode_minus'] = False

# --- Resource Loading ---
BASE_DIR = r'C:\Users\14180\Semiconductor yield prediction and root cause analysis platform\secom'
MODEL_PATH = os.path.join(BASE_DIR, 'yield_prediction_model.joblib')
CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'secom_cleaned.csv')
CHART_PATH = os.path.join(BASE_DIR, 'feature_importance.png')

@st.cache_resource
def load_model(path):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        st.error(f"模型文件未找到: {path}。请先运行 analyze_features.py。")
        return None

@st.cache_data
def load_data(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        st.error(f"数据文件未找到: {path}。请先运行 clean_data.py。")
        return None

# --- Main Application ---
def main():
    st.title("📊 半导体良率分析与异常预测报告")

    model = load_model(MODEL_PATH)
    df = load_data(CLEANED_DATA_PATH)

    if model is None or df is None:
        return

    X = df.drop(columns=['label', 'timestamp'])
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    top_5_features = feature_importances.head(5).index

    # --- 1. Root Cause Analysis Section ---
    st.header("根本原因分析 (Root Cause Analysis)")
    st.subheader("影响产品失败的关键特征")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        if os.path.exists(CHART_PATH):
            st.image(CHART_PATH, caption="特征重要性排序")
        else:
            st.warning("特征重要性图表未找到。")
    
    with col2:
        st.subheader("关键特征在正常/异常样本中的分布")
        plot_df = X[top_5_features].copy()
        plot_df['label'] = y.map({0: '正常 (Pass)', 1: '异常 (Fail)'})
        
        fig, axes = plt.subplots(len(top_5_features), 1, figsize=(10, 15))
        for i, feature in enumerate(top_5_features):
            sns.boxplot(data=plot_df, x=feature, y='label', ax=axes[i])
            if zh_font:
                axes[i].set_title(f'{feature} 分布', fontproperties=zh_font, fontsize=12)
                axes[i].set_yticklabels(axes[i].get_yticklabels(), fontproperties=zh_font)
            else:
                axes[i].set_title(f'{feature} Distribution')
            axes[i].set_ylabel('')
        fig.tight_layout()
        st.pyplot(fig)

    # --- 2. Model Performance Section ---
    st.header("模型性能评估")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)

    perf_col1, perf_col2 = st.columns(2)
    with perf_col1:
        st.metric(label="模型在测试集上的准确率 (Accuracy)", value=f"{accuracy:.2%}")
        st.metric(label="AUC-ROC 分数", value=f"{roc_auc:.4f}", help="模型区分正负样本的能力，越接近1越好。")
    
    with perf_col2:
        st.subheader("混淆矩阵 (Confusion Matrix)")
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        if zh_font:
            ax_cm.set_xlabel('预测值', fontproperties=zh_font)
            ax_cm.set_ylabel('真实值', fontproperties=zh_font)
            ax_cm.set_xticklabels(['正常', '异常'], fontproperties=zh_font)
            ax_cm.set_yticklabels(['正常', '异常'], fontproperties=zh_font)
        else:
            ax_cm.set_xlabel('Predicted')
            ax_cm.set_ylabel('True')
            ax_cm.set_xticklabels(['Pass', 'Fail'])
            ax_cm.set_yticklabels(['Pass', 'Fail'])
        st.pyplot(fig_cm)

    # --- 3. Interactive Prediction Section ---
    st.header("良率异常实时预测器")
    st.write("请在下方调整最重要的几个传感器读数，以预测良率是否会异常。参考上方的分布图来设置有意义的数值。")

    baseline_input = X_train.mean()
    input_values = {}

    for feature in top_5_features:
        min_val = float(X[feature].min())
        max_val = float(X[feature].max())
        default_value = float(X_train[feature].mean())
        input_values[feature] = st.slider(f"调整 {feature} 的值", min_val, max_val, default_value, step=(max_val-min_val)/1000)

    if st.button("开始预测", type="primary"):
        prediction_input = baseline_input.copy()
        for feature, value in input_values.items():
            prediction_input[feature] = value
        
        prediction_df = pd.DataFrame([prediction_input])
        
        prediction = model.predict(prediction_df)[0]
        prediction_proba = model.predict_proba(prediction_df)[0]

        if prediction == 1:
            st.error(f"预测结果: **异常 (Fail)** (置信度: {prediction_proba[1]:.2%})")
        else:
            st.success(f"预测结果: **正常 (Pass)** (置信度: {prediction_proba[0]:.2%})")

if __name__ == "__main__":
    main()
