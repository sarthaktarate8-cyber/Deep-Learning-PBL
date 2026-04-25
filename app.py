import os
import sys
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import io
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
sys.path.insert(0, str(Path(__file__).parent))
from predict import preprocess_input_image, predict_currency
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "fake_currency_detector.h5"
BEST_MODEL_PATH = BASE_DIR / "model" / "best_model.h5"
PLOTS_DIR = BASE_DIR / "plots"
TEMP_DIR = BASE_DIR / "temp_uploads"
TEMP_DIR.mkdir(exist_ok=True)
st.set_page_config(
    page_title="Fake Currency Detector",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="expanded"
)
def load_custom_css():
    st.markdown("""
    <style>
    /* ── Google Font Import ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    /* ── Root Variables ── */
    :root {
        --primary: #6C63FF;
        --primary-dark: #5A52D5;
        --success: #00D68F;
        --danger: #FF3D71;
        --warning: #FFAA00;
        --bg-dark: #0F0F1A;
        --bg-card: #1A1A2E;
        --bg-card-hover: #222240;
        --text-primary: #FFFFFF;
        --text-secondary: #A0A0B8;
        --border-color: #2D2D52;
        --gradient-1: linear-gradient(135deg, #6C63FF 0%, #3B82F6 100%);
        --gradient-success: linear-gradient(135deg, #00D68F 0%, #00B87C 100%);
        --gradient-danger: linear-gradient(135deg, #FF3D71 0%, #FF1744 100%);
    }
    /* ── Global Styles ── */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    /* ── Header Hero Section ── */
    .hero-section {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 20px;
        padding: 40px;
        margin-bottom: 30px;
        text-align: center;
        border: 1px solid rgba(108, 99, 255, 0.2);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        position: relative;
        overflow: hidden;
    }
    .hero-section::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(108, 99, 255, 0.06) 0%, transparent 70%);
        animation: pulse-bg 4s ease-in-out infinite;
    }
    @keyframes pulse-bg {
        0%, 100% { transform: scale(1); opacity: 0.5; }
        50% { transform: scale(1.05); opacity: 1; }
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C63FF, #3B82F6, #00D68F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 10px;
        position: relative;
        z-index: 1;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #A0A0B8;
        position: relative;
        z-index: 1;
    }
    /* ── Result Cards ── */
    .result-card {
        border-radius: 16px;
        padding: 30px;
        margin: 15px 0;
        border: 1px solid rgba(108, 99, 255, 0.15);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3);
    }
    .result-real {
        background: linear-gradient(135deg, rgba(0, 214, 143, 0.1) 0%, rgba(0, 184, 124, 0.05) 100%);
        border-color: rgba(0, 214, 143, 0.3);
    }
    .result-fake {
        background: linear-gradient(135deg, rgba(255, 61, 113, 0.1) 0%, rgba(255, 23, 68, 0.05) 100%);
        border-color: rgba(255, 61, 113, 0.3);
    }
    .prediction-label {
        font-size: 2.2rem;
        font-weight: 800;
        text-align: center;
        margin: 10px 0;
        letter-spacing: 1px;
    }
    .label-real { color: #00D68F; }
    .label-fake { color: #FF3D71; }
    /* ── Metric Cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1A1A2E 0%, #222240 100%);
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        border: 1px solid rgba(108, 99, 255, 0.15);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: rgba(108, 99, 255, 0.4);
        transform: translateY(-3px);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #6C63FF;
        margin: 5px 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #A0A0B8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    /* ── Progress Bar Custom ── */
    .confidence-bar-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 4px;
        margin: 10px 0;
    }
    .confidence-bar {
        height: 28px;
        border-radius: 10px;
        transition: width 1.5s ease-in-out;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 0.85rem;
        color: white;
        text-shadow: 0 1px 2px rgba(0,0,0,0.3);
    }
    .bar-real {
        background: linear-gradient(90deg, #00D68F, #00B87C);
    }
    .bar-fake {
        background: linear-gradient(90deg, #FF3D71, #FF1744);
    }
    /* ── Upload Zone ── */
    .upload-zone {
        border: 2px dashed rgba(108, 99, 255, 0.4);
        border-radius: 16px;
        padding: 40px;
        text-align: center;
        transition: all 0.3s ease;
        background: rgba(108, 99, 255, 0.03);
    }
    .upload-zone:hover {
        border-color: rgba(108, 99, 255, 0.7);
        background: rgba(108, 99, 255, 0.06);
    }
    /* ── Info Badge ── */
    .info-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 4px;
    }
    .badge-real {
        background: rgba(0, 214, 143, 0.15);
        color: #00D68F;
        border: 1px solid rgba(0, 214, 143, 0.3);
    }
    .badge-fake {
        background: rgba(255, 61, 113, 0.15);
        color: #FF3D71;
        border: 1px solid rgba(255, 61, 113, 0.3);
    }
    /* ── Sidebar Styles ── */
    .sidebar-info {
        background: linear-gradient(135deg, #1A1A2E, #222240);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        border: 1px solid rgba(108, 99, 255, 0.15);
    }
    /* ── Footer ── */
    .footer-text {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        margin-top: 30px;
        padding: 20px 0;
        border-top: 1px solid rgba(255,255,255,0.05);
    }
    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-in {
        animation: fadeInUp 0.6s ease-out forwards;
    }
    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)
@st.cache_resource
def load_model_cached():
    if BEST_MODEL_PATH.exists():
        model = load_model(str(BEST_MODEL_PATH))
    elif MODEL_PATH.exists():
        model = load_model(str(MODEL_PATH))
    else:
        return None
    return model
def render_hero():
    st.markdown("""
    <div class="hero-section">
        <div class="hero-title">💵 Fake Currency Detector</div>
        <div class="hero-subtitle">
            AI-Powered Currency Authentication using Deep Learning & Computer Vision
        </div>
    </div>
    """, unsafe_allow_html=True)
def render_sidebar():
    with st.sidebar:
        st.markdown("## 🔍 About")
        st.markdown("""
        <div class="sidebar-info">
            <p>This system uses a <strong>Convolutional Neural Network (CNN)</strong>
            trained on Indian currency note images to detect counterfeit notes.</p>
            <br>
            <p><strong>Supported Notes:</strong> ₹500, ₹2000</p>
            <br>
            <p><strong>Model:</strong> Custom CNN with 4 Conv blocks</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("## 📋 How to Use")
        st.markdown("""
        1. **Upload** a currency note image
        2. **Wait** for the AI to analyze
        3. **View** the prediction result
        4. **Check** confidence scores
        """)
        st.markdown("## 🧠 Model Architecture")
        st.markdown("""
        ```
        Input (128×128×3)
        ├── Conv2D(32) + BN + MaxPool
        ├── Conv2D(64) + BN + MaxPool
        ├── Conv2D(128) + BN + MaxPool
        ├── Conv2D(256) + BN + MaxPool
        ├── Flatten
        ├── Dense(512) + Dropout(0.5)
        ├── Dense(256) + Dropout(0.3)
        └── Dense(1) + Sigmoid
        ```
        """)
        if (PLOTS_DIR / "training_history.png").exists():
            st.markdown("## 📊 Training History")
            st.image(str(PLOTS_DIR / "training_history.png"),
                     use_container_width=True)
        if (PLOTS_DIR / "confusion_matrix.png").exists():
            st.markdown("## 🔢 Confusion Matrix")
            st.image(str(PLOTS_DIR / "confusion_matrix.png"),
                     use_container_width=True)
def render_confidence_bar(confidence, is_real):
    bar_class = "bar-real" if is_real else "bar-fake"
    st.markdown(f"""
    <div class="confidence-bar-container">
        <div class="confidence-bar {bar_class}" style="width: {confidence}%;">
            {confidence:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)
def render_metrics(result):
    is_real = result['prediction'] == 'REAL'
    card_class = "result-real" if is_real else "result-fake"
    label_class = "label-real" if is_real else "label-fake"
    icon = "✅" if is_real else "❌"
    st.markdown(f"""
    <div class="result-card {card_class} animate-in">
        <p class="prediction-label {label_class}">
            {icon} Currency is {result['prediction']}
        </p>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card animate-in">
            <div class="metric-label">Confidence</div>
            <div class="metric-value">{result['confidence']}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card animate-in">
            <div class="metric-label">Authenticity</div>
            <div class="metric-value">{result['authenticity']}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        badge_class = "badge-real" if is_real else "badge-fake"
        st.markdown(f"""
        <div class="metric-card animate-in">
            <div class="metric-label">Verdict</div>
            <div class="metric-value">
                <span class="info-badge {badge_class}">{result['prediction']} NOTE</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
def render_probability_chart(result):
    fig, ax = plt.subplots(figsize=(8, 3))
    categories = ['REAL', 'FAKE']
    probabilities = [result['prob_real'] * 100, result['prob_fake'] * 100]
    colors = ['#00D68F', '#FF3D71']
    bars = ax.barh(categories, probabilities, color=colors, height=0.5,
                   edgecolor='none', alpha=0.9)
    for bar, prob in zip(bars, probabilities):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f'{prob:.1f}%', va='center', fontsize=13,
                fontweight='bold', color='white')
    ax.set_xlim(0, 110)
    ax.set_xlabel('Probability (%)', fontsize=11, color='#A0A0B8')
    ax.set_title('Class Probability Distribution', fontsize=13,
                 fontweight='bold', color='white', pad=15)
    ax.set_facecolor('#0E1117')
    fig.set_facecolor('#0E1117')
    ax.tick_params(colors='#A0A0B8', labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#2D2D52')
    ax.spines['left'].set_color('#2D2D52')
    ax.xaxis.label.set_color('#A0A0B8')
    for label in ax.get_yticklabels():
        label.set_color('white')
        label.set_fontweight('bold')
    plt.tight_layout()
    return fig
def main():
    load_custom_css()
    render_sidebar()
    render_hero()
    model = load_model_cached()
    if model is None:
        st.error("⚠️ **No trained model found!** Please run `python train_model.py` first.")
        st.info("Steps to get started:\n"
                "1. Run `python prepare_dataset.py` to prepare the dataset\n"
                "2. Run `python train_model.py` to train the CNN model\n"
                "3. Restart this app with `streamlit run app.py`")
        return
    st.markdown("### 📤 Upload Currency Note Image")
    uploaded_file = st.file_uploader(
        "Choose a currency note image...",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a clear image of a ₹500 or ₹2000 currency note"
    )
    if uploaded_file is not None:
        temp_path = str(TEMP_DIR / uploaded_file.name)
        with open(temp_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        col_img, col_proc = st.columns(2)
        with col_img:
            st.markdown("#### 🖼️ Original Image")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
        with col_proc:
            st.markdown("#### 🔬 Preprocessed (128×128)")
            proc_img = cv2.imread(temp_path)
            proc_img = cv2.GaussianBlur(proc_img, (3, 3), 0)
            proc_img = cv2.resize(proc_img, (128, 128))
            proc_img = cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB)
            st.image(proc_img, use_container_width=True)
        st.markdown("---")
        with st.spinner("🔄 Analyzing currency note..."):
            result = predict_currency(model, temp_path)
        st.markdown("### 🎯 Prediction Results")
        render_metrics(result)
        st.markdown("")  
        st.markdown("#### 📊 Confidence Meter")
        is_real = result['prediction'] == 'REAL'
        render_confidence_bar(result['confidence'], is_real)
        st.markdown("#### 🛡️ Authenticity Score")
        render_confidence_bar(result['authenticity'], result['authenticity'] >= 50)
        st.markdown("#### 📈 Probability Distribution")
        prob_fig = render_probability_chart(result)
        st.pyplot(prob_fig)
        plt.close(prob_fig)
        st.markdown("#### 📋 Detailed Analysis")
        detail_col1, detail_col2 = st.columns(2)
        with detail_col1:
            st.markdown(f"""
            | Metric | Value |
            |--------|-------|
            | **Prediction** | {result['prediction']} NOTE |
            | **Confidence** | {result['confidence']}% |
            | **Authenticity** | {result['authenticity']}% |
            """)
        with detail_col2:
            st.markdown(f"""
            | Class | Probability |
            |-------|------------|
            | **Real** | {result['prob_real']:.4f} ({result['prob_real']*100:.2f}%) |
            | **Fake** | {result['prob_fake']:.4f} ({result['prob_fake']*100:.2f}%) |
            """)
        try:
            os.remove(temp_path)
        except OSError:
            pass
    else:
        st.markdown("""
        <div class="upload-zone">
            <p style="font-size: 3rem; margin-bottom: 10px;">📷</p>
            <p style="font-size: 1.1rem; color: #A0A0B8;">
                Drag and drop a currency note image here
            </p>
            <p style="font-size: 0.85rem; color: #666;">
                Supported formats: JPG, JPEG, PNG, BMP
            </p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("""
    <div class="footer-text">
        💵 Fake Currency Detection System • Powered by Deep Learning & CNN<br>
        Built with TensorFlow, Keras & Streamlit
    </div>
    """, unsafe_allow_html=True)
if __name__ == '__main__':
    main()
