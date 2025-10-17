
import streamlit as st
import numpy as np
import tensorflow as tf
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from skimage.transform import resize

# --- Matplotlib 中文显示配置 ---
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# --- 页面配置 ---
st.set_page_config(
    page_title="晶圆缺陷检测系统",
    page_icon="🤖",
    layout="wide"
)

# --- 资源加载 ---
@st.cache_resource
def load_keras_model(model_path):
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"加载模型失败: {e}")
        return None

@st.cache_data
def load_npz_data(data_path):
    try:
        data = np.load(data_path, allow_pickle=True)
        return data['val_X'], data['val_y'], data['encoder_classes']
    except Exception as e:
        st.error(f"加载数据失败: {e}")
        return None, None, None

# --- 主应用逻辑 ---
def main():
    st.title("🤖 半导体晶圆缺陷智能检测系统")
    st.write("这是一个基于深度学习的晶圆缺陷分类应用。请在左侧边栏选择一个验证集中的样本进行测试。")

    # 定义文件路径
    base_dir = r'C:\Users\14180\Intelligent classification of wafer defects'
    model_path = os.path.join(base_dir, 'wafer_defect_model.h5')
    data_path = os.path.join(base_dir, 'processed_data.npz')

    # 加载资源
    model = load_keras_model(model_path)
    val_X, val_y, encoder_classes = load_npz_data(data_path)

    if model is None:
        st.warning("模型加载失败，应用无法运行。")
        return

    # --- 新增功能：用户上传自己的图片 --- 
    st.header("上传您自己的晶圆图进行预测")
    uploaded_file = st.file_uploader("选择一张晶圆缺陷图片...", type=['png', 'jpg', 'jpeg', 'bmp', 'tif'])

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert('L')
            image_array = np.array(image)

            fig_uploaded, ax_uploaded = plt.subplots()
            ax_uploaded.imshow(image_array, cmap='viridis', interpolation='none')
            ax_uploaded.set_title("您上传的图片")
            ax_uploaded.axis('off')
            st.pyplot(fig_uploaded)
            
            # --- 最终修正版核心预处理步骤 ---
            # 1. 将上传的图片(0-255范围)映射到原始的(0,1,2)范围
            # 使用阈值进行映射: <85 -> 0, 85-170 -> 1, >170 -> 2
            mapped_array = np.zeros_like(image_array)
            mapped_array[image_array > 85] = 1
            mapped_array[image_array > 170] = 2

            # 2. 调整尺寸 (skimage会将0-2范围归一化到0-1)
            resized_image = resize(mapped_array, (32, 32), anti_aliasing=True)
            
            # 3. 除以2.0，与训练时保持完全一致！
            normalized_image = resized_image / 2.0
            
            # 4. 增加batch和channel维度
            img_for_pred = normalized_image.reshape(1, 32, 32, 1)

            # 进行预测
            with st.spinner('模型正在分析中...'):
                prediction_probs = model.predict(img_for_pred)[0]
                predicted_index = np.argmax(prediction_probs)
                predicted_name = encoder_classes[predicted_index]
                
                st.success(f"✔️ 模型预测结果为: **{predicted_name}**")
                
                st.write("**各类别预测概率:**")
                prob_df = pd.DataFrame(prediction_probs, index=encoder_classes, columns=['概率'])
                st.bar_chart(prob_df)

        except Exception as e:
            st.error(f"处理上传的图片时出错: {e}")
    
    st.divider()

    # --- 原有功能：使用验证集进行测试 ---
    if val_X is not None:
        st.header("或者，从验证集中选择样本进行测试")
        st.sidebar.header("验证集样本选择")
        sample_index = st.sidebar.slider(
            "选择一个验证集样本索引", 
            0, 
            len(val_X) - 1, 
            100
        )
        st.sidebar.write(f"当前选择样本: #{sample_index}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("样本预览")
            image_val = val_X[sample_index]
            true_label_index = val_y[sample_index]
            true_label_name = encoder_classes[true_label_index]
            
            fig, ax = plt.subplots()
            ax.imshow(image_val.squeeze(), cmap='viridis', interpolation='none')
            ax.set_title(f"真实标签: {true_label_name}")
            ax.axis('off')
            st.pyplot(fig)

        with col2:
            st.subheader("模型预测")
            if st.button("对该验证集样本进行预测", type="primary"):
                with st.spinner('模型正在分析中...'):
                    img_for_pred_val = np.expand_dims(image_val, axis=0)
                    prediction_probs_val = model.predict(img_for_pred_val)[0]
                    predicted_index_val = np.argmax(prediction_probs_val)
                    predicted_name_val = encoder_classes[predicted_index_val]

                    st.write("**预测结果:**")
                    if predicted_name_val == true_label_name:
                        st.success(f"✔️ 预测正确！模型预测为: **{predicted_name_val}**")
                    else:
                        st.error(f"❌ 预测错误。模型预测为: **{predicted_name_val}**，但真实标签是: **{true_label_name}**")
                    
                    st.write("**各类别预测概率:**")
                    prob_df_val = pd.DataFrame(prediction_probs_val, index=encoder_classes, columns=['概率'])
                    st.bar_chart(prob_df_val)

if __name__ == "__main__":
    main()
