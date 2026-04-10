import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Animal AI Classifier", layout="centered")

# --- 2. CLEAN WHITE-BLUE UI CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;700&family=Poppins:wght@300;400;600&display=swap');

    /* Background Putih Bersih dengan sedikit aksen Biru */
    .stApp {
        background: linear-gradient(135deg, #a4badb 10%, #c3cfe2 100%);
        font-family: 'Poppins', sans-serif;
    }

    /* Container Utama: Putih Bersih (Neumorphism Style) */
    .main-card {
        background: white;
        border-radius: 30px;
        padding: 40px;
        text-align: center;
        box-shadow: 20px 20px 60px #bebebe, -20px -20px 60px #ffffff;
        margin-top: 20px;
    }

    /* Judul: Biru Modern */
    .clean-title {
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
        color: #2c3e50;
        font-size: 2.8rem;
        margin-bottom: 5px;
        letter-spacing: -1px;
    }

    .clean-subtitle {
        color: #7f8c8d;
        font-size: 0.9rem;
        margin-bottom: 40px;
        font-weight: 400;
    }

    /* Area Drag n Drop: Biru Muda Lembut */
    .stFileUploader section {
        background: #f8fbff !important;
        border: 2px dashed #adcce9 !important;
        border-radius: 20px !important;
        padding: 50px 20px !important;
        transition: 0.3s;
    }
    
    .stFileUploader section:hover {
        border-color: #3498db !important;
        background: #f0f7ff !important;
    }

    /* Tombol Upload (Browse Files) */
    .stFileUploader button {
        background: #3498db !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 8px 20px !important;
        border: none !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(52, 152, 219, 0.3);
    }

    /* Sembunyikan Label Bawaan */
    .stFileUploader label { display: none; }

    /* Card Hasil Analisis */
    .result-container {
        background: #f1f4f9;
        border-radius: 20px;
        padding: 25px;
        margin-top: 30px;
        text-align: left;
        border: 1px solid #e1e8f0;
    }

    /* Progress Bar Warna Biru */
    .stProgress > div > div > div > div {
        background-color: #3498db !important;
    }
    
    h3, p, span {
        color: #2c3e50 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. MODEL ARCHITECTURE (MobileNetV2) ---
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.base_model = models.mobilenet_v2(weights=None)
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 3) 
        )
    def forward(self, x):
        return self.base_model(x)

# --- 4. LOAD & PREPROCESS ---
@st.cache_resource
def load_model():
    model = Net()
    try:
        model.load_state_dict(torch.load('animal_classifier_optimized.pth', map_location='cpu'))
        model.eval()
        return model
    except:
        return None

model = load_model()
labels_map = {0: 'Cat (Kucing)', 1: 'Dog (Anjing)', 2: 'Wild (Hewan Liar)'}

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# --- 5. TAMPILAN FRONTEND ---
st.markdown('<div class="main-card">', unsafe_allow_html=True)
st.markdown('<h1 class="clean-title">Animal Classifier AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="clean-subtitle">Advanced Image Recognition Technology</p>', unsafe_allow_html=True)

# Drag n Drop Zone
uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div style="border-radius:20px; overflow:hidden; border:4px solid #f1f4f9;">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        if model:
            # Jalankan AI
            img_tensor = transform(image).unsqueeze(0)
            with torch.no_grad():
                output = model(img_tensor)
                prob = torch.nn.functional.softmax(output, dim=1)[0]
                pred = torch.argmax(output, dim=1).item()
            
            # Tampilan Hasil
            st.markdown(f"""
                <div class="result-container">
                    <p style="color:#3498db; margin:0; font-size:0.75rem; font-weight:bold; letter-spacing:1px;">ANALYSIS RESULT</p>
                    <h2 style="color:#2c3e50; margin:5px 0;">{labels_map[pred]}</h2>
                    <p style="color:#7f8c8d; margin-bottom:10px;">Confidence Score: {prob[pred]*100:.2f}%</p>
                </div>
            """, unsafe_allow_html=True)
            st.progress(float(prob[pred]))
        else:
            st.error("Model file (.pth) not found.")

st.markdown('</div>', unsafe_allow_html=True)

# Footer Stats
st.write("")
c1, c2, c3 = st.columns(3)
c1.metric("Model", "MobileNetV2")
c2.metric("Accuracy", "Optimized")
c3.metric("Resolution", "128x128px")