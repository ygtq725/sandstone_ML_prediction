# -*- coding: utf-8 -*-
import streamlit as st
import streamlit.components.v1 as components
import pickle
import joblib
import numpy as np
import shap
import pandas as pd
import matplotlib.pyplot as plt


# --- 0. 辅助函数：用于在Streamlit中显示交互式SHAP图 ---
def st_shap(plot, height=None):
    shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
    components.html(shap_html, height=height if height else 150, scrolling=True)


# --- 1. 缓存加载资源 ---
@st.cache_resource
def load_artifacts():
    # 载入模型
    model = joblib.load("saved_models/Best_Model_Optimized.pkl")

    # 载入特征名称
    try:
        feature_names = joblib.load("saved_models/feature_names1.pkl")
    except Exception:
        with open("saved_models/feature_names.pkl", "rb") as f:
            feature_names = pickle.load(f)

    # 载入 Scaler（如果存在且模型需要，否则置为None）
    scaler = None
    try:
        scaler = joblib.load("saved_models/scaler1.pkl")
        print("Scaler加载成功")
    except Exception:
        print("未找到Scaler（树模型通常不需要缩放），将跳过缩放步骤")

    return model, scaler, feature_names


# 初始化加载
try:
    model, scaler, feature_names = load_artifacts()
except FileNotFoundError:
    st.error("❌ 错误：找不到模型文件，请检查 saved_models/ 目录下是否有 .pkl 文件。")
    st.stop()

# --- 2. 页面配置 ---
st.set_page_config(page_title="冻融砂岩强度预测系统", layout="wide", page_icon="🏔️")
st.title("🏔️ UCS Intelligent Prediction System")

# --- 3. 创建标签页 ---
tab1, tab2 = st.tabs(["📝 Singleton prediction (manual input)", "📂 Batch Prediction (Upload to Excel)"])

# ==========================================
# 模式一：单例预测 (手动输入)
# ==========================================
with tab1:
    st.info("Please enter sample features and predict its uniaxial compressive strength (UCS, MPa)。")

    with st.form("single_predict_form"):
        inputs = {}
        n_cols = 4 if len(feature_names) > 10 else 2
        cols = st.columns(n_cols)

        for i, feat in enumerate(feature_names):
            with cols[i % n_cols]:
                inputs[feat] = st.number_input(f"{feat}", value=0.0, format="%.4f")

        submitted = st.form_submit_button("🚀 Predict")

    if submitted:
        x_df = pd.DataFrame([inputs], columns=feature_names)

        try:
            # ---- 数据预处理（兼容有无Scaler） ----
            if scaler is not None:
                x_scaled = scaler.transform(x_df)
            else:
                x_scaled = x_df.values  # 树模型直接传入原始值

            # ---- 预测（回归） ----
            prediction = model.predict(x_scaled)[0]  # 注意：这里是数值，不是概率

            # ---- 显示结果 ----
            st.divider()
            c1, c2 = st.columns([1, 2])
            with c1:
                st.subheader("预测结果")
                st.metric("预测 UCS 强度", f"{prediction:.2f} MPa")
                # 根据业务常识设定阈值（请根据实际数据调整，例如均值或中位数）
                threshold = 30.0  # 示例阈值，你可以改成实际数据的中位数
                if prediction > threshold:
                    st.success("🟢 高强度岩石")
                else:
                    st.warning("🟡 低强度岩石")

            # ---- SHAP 解释 ----
            with c2:
                st.subheader("个体归因分析")
                with st.spinner("正在计算特征贡献度..."):
                    explainer = shap.TreeExplainer(model)
                    # 注意：SHAP解释时，传入的数据也应与预测时一致（原始值或缩放值）
                    if scaler is not None:
                        shap_input = x_scaled
                    else:
                        shap_input = x_df.values

                    shap_values_all = explainer.shap_values(shap_input)

                    # 处理shap_values格式（回归任务通常返回单数组）
                    if isinstance(shap_values_all, list):
                        shap_values = shap_values_all[1]  # 分类任务才需要
                        base_value = explainer.expected_value[1]
                    else:
                        shap_values = shap_values_all
                        base_value = explainer.expected_value
                        if isinstance(base_value, np.ndarray):
                            base_value = base_value[0]

                    # 1. 瀑布图
                    st.markdown("**1. 瀑布图 (Waterfall Plot)** - 展示累积贡献")
                    explanation = shap.Explanation(
                        values=shap_values[0],
                        base_values=base_value,
                        data=x_df.iloc[0],  # 原始数据展示更直观
                        feature_names=feature_names
                    )
                    fig = plt.figure(figsize=(10, 5))
                    shap.plots.waterfall(explanation, max_display=10, show=False)
                    st.pyplot(fig, bbox_inches='tight')
                    plt.close(fig)

                    # 2. 力图
                    st.markdown("**2. 力图 (Force Plot)**")
                    st.caption("鼠标悬停查看具体数值。")
                    force_plot_html = shap.force_plot(
                        base_value,
                        shap_values[0],
                        x_df.iloc[0],
                        feature_names=feature_names,
                        matplotlib=False
                    )
                    st_shap(force_plot_html, height=160)

        except Exception as e:
            st.error(f"运行出错: {e}")
            import traceback

            st.text(traceback.format_exc())

# ==========================================
# 模式二：批量预测 (上传Excel)
# ==========================================
with tab2:
    st.info("上传包含多个样本的Excel或CSV文件，批量预测UCS强度。")

    with st.expander("📥 下载数据模板"):
        st.write("请确保表格包含以下列名：")
        st.code(str(feature_names), language="python")
        template_df = pd.DataFrame(columns=['Sample_ID'] + feature_names)
        csv = template_df.to_csv(index=False).encode('utf-8')
        st.download_button("下载 CSV 模板", csv, "prediction_template.csv", "text/csv")

    uploaded_file = st.file_uploader("上传文件", type=["xlsx", "csv"])

    if uploaded_file:
        try:
            if uploaded_file.name.endswith('.csv'):
                try:
                    df_upload = pd.read_csv(uploaded_file)
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    df_upload = pd.read_csv(uploaded_file, encoding='gbk')
            else:
                df_upload = pd.read_excel(uploaded_file)

            st.write(f"✅ 成功读取 {len(df_upload)} 条数据。")

            df_upload.columns = df_upload.columns.str.strip()
            missing_cols = [col for col in feature_names if col not in df_upload.columns]

            if missing_cols:
                st.error(f"❌ 文件缺少以下必要特征列：\n{missing_cols}")
            else:
                X_batch = df_upload[feature_names]

                # 预处理
                if scaler is not None:
                    X_batch_scaled = scaler.transform(X_batch)
                else:
                    X_batch_scaled = X_batch.values

                # 预测（回归）
                predictions = model.predict(X_batch_scaled)

                # 组装结果
                df_result = df_upload.copy()
                df_result['预测UCS (MPa)'] = np.round(predictions, 4)

                st.subheader("📊 预测结果概览")
                st.dataframe(df_result)

                csv_result = df_result.to_csv(index=False).encode('utf-8-sig')
                st.download_button("💾 下载预测结果 (.csv)", csv_result, "batch_predictions.csv", "text/csv")

                # 深入分析：查看特定样本SHAP
                st.divider()
                st.subheader("🔍 深入分析：查看特定样本的SHAP解释")
                selected_index = st.selectbox(
                    "选择要分析的行号 (Index)",
                    options=df_result.index,
                    format_func=lambda x: f"行 {x} (预测值: {df_result.loc[x, '预测UCS (MPa)']:.2f} MPa)"
                )

                if st.button("解释该样本"):
                    x_single_df = X_batch.iloc[[selected_index]]
                    if scaler is not None:
                        x_single_scaled = X_batch_scaled[selected_index].reshape(1, -1)
                    else:
                        x_single_scaled = x_single_df.values

                    explainer = shap.TreeExplainer(model)
                    shap_values_all = explainer.shap_values(x_single_scaled)

                    if isinstance(shap_values_all, list):
                        sv = shap_values_all[1][0]
                        bv = explainer.expected_value[1]
                    else:
                        sv = shap_values_all[0]
                        bv = explainer.expected_value
                        if isinstance(bv, np.ndarray):
                            bv = bv[0]

                    st.markdown("**瀑布图**")
                    exp = shap.Explanation(
                        values=sv, base_values=bv,
                        data=x_single_df.iloc[0], feature_names=feature_names
                    )
                    fig_batch = plt.figure(figsize=(10, 5))
                    shap.plots.waterfall(exp, max_display=10, show=False)
                    st.pyplot(fig_batch, bbox_inches='tight')
                    plt.close(fig_batch)

                    st.markdown("**力图**")
                    force_plot_html_batch = shap.force_plot(
                        bv, sv, x_single_df.iloc[0],
                        feature_names=feature_names, matplotlib=False
                    )
                    st_shap(force_plot_html_batch, height=160)

        except Exception as e:
            st.error(f"处理文件时发生错误: {e}")