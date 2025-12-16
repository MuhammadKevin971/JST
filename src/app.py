# src/app.py
import os
import time
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import altair as alt
import av
from PIL import Image, ImageDraw
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

# ==========================================
# 1) PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="NeuroStress AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "# NeuroStress AI Detector\nAffective computing demo (ResNet-18) for student stress level prediction."
    }
)

# ==========================================
# 2) STYLING — PUBLISH-READY
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Hide default Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Layout spacing */
.block-container { padding-top: 1.6rem; padding-bottom: 2.4rem; }

/* Subtle background gradient */
.stApp {
  background: radial-gradient(1200px 600px at 20% 0%, rgba(0,201,255,0.12), transparent 60%),
              radial-gradient(900px 500px at 80% 20%, rgba(255,82,82,0.10), transparent 55%),
              #0E0F12;
}

/* Global text colors */
h1, h2, h3, h4, h5, h6, p, span, div { color: #EDEDED; }
a { color: #7ad7ff; }

/* Cards */
.card {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 16px;
  padding: 18px 18px 16px 18px;
}
.card-soft {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: 16px;
  padding: 16px;
}
.card-title {
  font-size: 0.95rem;
  color: rgba(255,255,255,0.72);
  margin: 0 0 6px 0;
}
.kpi {
  font-size: 1.45rem;
  font-weight: 800;
  margin: 0;
}
.muted { color: rgba(255,255,255,0.68); font-size: 0.95rem; }
.tiny { color: rgba(255,255,255,0.55); font-size: 0.85rem; }

/* Hero */
.hero-title {
  font-size: 3.0rem;
  font-weight: 900;
  margin: 0 0 4px 0;
  letter-spacing: -0.02em;
}
.hero-sub {
  font-size: 1.08rem;
  color: rgba(255,255,255,0.72);
  margin: 0 0 12px 0;
}
.badge {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  color: rgba(255,255,255,0.78);
  font-size: 0.85rem;
  margin-right: 8px;
  margin-top: 6px;
}

/* Result card */
.result-card {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 16px;
  padding: 18px;
  margin-bottom: 12px;
}

/* File uploader */
[data-testid="stFileUploader"] {
  border: 1px dashed rgba(255,255,255,0.18);
  border-radius: 14px;
  padding: 10px;
  background: rgba(255,255,255,0.02);
}

/* Sidebar border */
section[data-testid="stSidebar"] {
  border-right: 1px solid rgba(255,255,255,0.06);
  background: rgba(0,0,0,0.12);
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3) BACKEND LOGIC
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_stress_model.pth")
TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")

@st.cache_resource
def get_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

CLASS_UI_CONFIG = {
    "low":    {"label": "Low Stress",    "color": "#00E676", "emoji": "😌", "desc": "Expression suggests calm & balanced state."},
    "medium": {"label": "Medium Stress", "color": "#FFC107", "emoji": "😐", "desc": "Mild tension detected — take a short break."},
    "high":   {"label": "High Stress",   "color": "#FF5252", "emoji": "😫", "desc": "High tension detected — relaxation recommended."}
}

def _safe_classes_from_dir(train_dir: str):
    if not os.path.exists(train_dir):
        return ["high", "low", "medium"]
    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    return classes if classes else ["high", "low", "medium"]

def pretty(lbl: str) -> str:
    return lbl.replace("_", " ").strip().title()

@st.cache_resource
def load_model_and_classes():
    classes = _safe_classes_from_dir(TRAIN_DIR)

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
    else:
        st.warning("⚠️ Model file not found. Using base model head (untrained) for demo.", icon="⚠️")

    model.to(DEVICE)
    model.eval()
    return model, classes

def detect_face(pil_img: Image.Image):
    cascade = get_face_cascade()
    img_arr = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))

    img_with_box = pil_img.copy()
    draw = ImageDraw.Draw(img_with_box)

    if len(faces) == 0:
        return None, img_with_box

    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
    draw.rectangle([x, y, x + w, y + h], outline="#00C9FF", width=4)
    return pil_img.crop((x, y, x + w, y + h)), img_with_box

@torch.no_grad()
def predict_stress(model, face_img: Image.Image, classes):
    img_tensor = TF(face_img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return classes[int(np.argmax(probs))], probs

def create_chart(classes, probs):
    if probs is None:
        probs = [0.0] * len(classes)

    df = pd.DataFrame({"Category": classes, "Confidence": probs})
    fixed_order = ['low', 'medium', 'high']
    df["Label"] = df["Category"].apply(pretty)

    order = [pretty(x) for x in fixed_order if x in classes]

    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=6).encode(
        x=alt.X(
            'Confidence:Q',
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format='%', title='Probability')
        ),
        y=alt.Y(
            'Label:N',
            sort=order,
            axis=alt.Axis(title=None, labelFontSize=12)
        ),
        color=alt.Color(
            'Category:N',
            legend=None,
            scale=alt.Scale(domain=['low', 'medium', 'high'],
                            range=['#00E676', '#FFC107', '#FF5252'])
        ),
        tooltip=[
            alt.Tooltip('Label:N', title='Class'),
            alt.Tooltip('Confidence:Q', title='Probability', format='.1%')
        ]
    )

    text = alt.Chart(df).mark_text(
        align='left',
        baseline='middle',
        dx=6,
        fontSize=12,
        color="#EDEDED"
    ).encode(
        x=alt.X('Confidence:Q'),
        y=alt.Y('Label:N', sort=order),
        text=alt.Text('Confidence:Q', format='.1%')
    )

    chart = (bars + text).properties(height=220).configure_view(
        strokeWidth=0
    ).configure_axis(
        grid=False,
        labelColor="#D9D9D9",
        titleColor="#D9D9D9",
        tickColor="#666"
    )
    return chart

def result_html(label, conf):
    info = CLASS_UI_CONFIG.get(label, {"label": pretty(label), "color": "#7ad7ff", "emoji": "🧠", "desc": ""})
    return f"""
    <div class="result-card" style="border-left: 6px solid {info['color']};">
      <div style="display:flex;align-items:center;gap:14px;">
        <div style="font-size:2.5rem;line-height:1;">{info['emoji']}</div>
        <div style="flex:1;">
          <div class="card-title">Predicted Stress Level</div>
          <div style="font-size:1.6rem;font-weight:900;margin:0;color:#FFF;">{info['label']}</div>
          <div class="muted" style="margin-top:2px;">{info['desc']}</div>
        </div>
        <div style="text-align:right;">
          <div class="card-title">Confidence</div>
          <div style="font-size:1.45rem;font-weight:900;color:{info['color']};">{conf*100:.1f}%</div>
        </div>
      </div>
    </div>
    """

# ==========================================
# 3.1) WEBRTC VIDEO PROCESSOR
# ==========================================
class StressVideoProcessor(VideoProcessorBase):
    """
    Real-time processor for WebRTC frames.
    - Throttles inference (e.g. every N ms) to keep it smooth.
    - Uses the same predict_stress + cascade as the rest of the app.
    """
    def __init__(self, model, classes, infer_interval_sec: float = 0.35):
        self.model = model
        self.classes = classes
        self.cascade = get_face_cascade()
        self.infer_interval_sec = float(infer_interval_sec)
        self._last_infer_t = 0.0
        self._last_label = None
        self._last_conf = 0.0
        self._last_probs = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        img_bgr = cv2.flip(img_bgr, 1)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        # pick largest face if any
        face_bbox = None
        if len(faces) > 0:
            face_bbox = max(faces, key=lambda f: f[2] * f[3])

        now = time.time()
        do_infer = (face_bbox is not None) and ((now - self._last_infer_t) >= self.infer_interval_sec)

        if do_infer:
            x, y, w, h = face_bbox
            face = img_bgr[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            pil_face = Image.fromarray(face_rgb)

            label, probs = predict_stress(self.model, pil_face, self.classes)
            conf = float(np.max(probs))

            self._last_infer_t = now
            self._last_label = label
            self._last_conf = conf
            self._last_probs = probs

        # draw bbox + latest result (even when not infer this frame)
        if face_bbox is not None:
            x, y, w, h = face_bbox
            label = self._last_label or "..."
            conf = self._last_conf or 0.0

            color = (0, 230, 118) if label == "low" else (255, 193, 7) if label == "medium" else (255, 82, 82)
            # OpenCV uses BGR
            color_bgr = (color[2], color[1], color[0])

            cv2.rectangle(img_bgr, (x, y), (x + w, y + h), color_bgr, 2)
            cv2.putText(
                img_bgr,
                f"{label.upper()} ({conf*100:.1f}%)",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color_bgr,
                2
            )
        else:
            cv2.putText(
                img_bgr,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (180, 180, 180),
                2
            )

        return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

# ==========================================
# 4) UI
# ==========================================
def main():
    model, classes = load_model_and_classes()

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("## 🧠 NeuroStress AI")
        st.markdown("<span class='badge'>v1.0 • demo</span><span class='badge'>ResNet-18</span>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        tips = st.toggle("Show capture tips", value=True)

        st.markdown("### 📌 System")
        st.write(f"**Device:** `{DEVICE.upper()}`")
        st.write(f"**Model file:** `{'FOUND' if os.path.exists(MODEL_PATH) else 'NOT FOUND'}`")
        st.write("**Classes:**")
        st.write([pretty(c) for c in classes])

        st.markdown("### 🎛 Live Camera")
        infer_interval = st.slider("Inference interval (sec)", 0.15, 1.00, 0.35, 0.05)
        st.caption("Smaller interval = more real-time but heavier CPU/GPU.")

        if tips:
            st.info("Tips: use good lighting, face the camera, remove heavy backlight, and keep your face centered.")

        st.markdown("---")
        st.caption("Disclaimer: This tool provides an ML-based indication from facial cues and is **not** a medical diagnosis.")

    # --- HERO ---
    st.markdown(f"""
    <div class="card">
      <div class="hero-title">NeuroStress AI</div>
      <div class="hero-sub">
        A publish-ready demo of an affective computing pipeline: face detection → CNN inference → stress level probability.
      </div>
      <span class="badge">Upload image</span>
      <span class="badge">Webcam snapshot</span>
      <span class="badge">Live camera (WebRTC)</span>
      <span class="badge">Softmax probabilities</span>
      <span class="badge">PyTorch • Streamlit</span>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # --- INFO ROW ---
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown("<div class='card-soft'><div class='card-title'>Use Case</div><div class='kpi'>Student Well-being</div><div class='tiny'>Early indication & self-awareness</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='card-soft'><div class='card-title'>Model</div><div class='kpi'>ResNet-18</div><div class='tiny'>Transfer learning (ImageNet)</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='card-soft'><div class='card-title'>Runtime</div><div class='kpi'>{DEVICE.upper()}</div><div class='tiny'>Optimized for inference</div></div>", unsafe_allow_html=True)

    st.write("")

    tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload Analysis", "📸 Webcam Snapshot", "🎥 Live Camera (WebRTC)", "ℹ️ Documentation"])

    # ==========================================
    # TAB 1 — UPLOAD
    # ==========================================
    with tab1:
        st.markdown("<div class='card'><h3 style='margin:0;'>Upload Analysis</h3><div class='muted'>Upload one face image. The system will detect the largest face and run CNN inference.</div></div>", unsafe_allow_html=True)
        st.write("")

        uploaded = st.file_uploader("Drop your image here (JPG/PNG)", type=['jpg', 'png', 'jpeg'], key="uploader_tab1")

        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            face_crop, img_boxed = detect_face(img)

            st.write("")
            col_left, col_right = st.columns([1.05, 1.0], gap="large")

            with col_left:
                st.markdown("<div class='card'><h4 style='margin:0 0 10px 0;'>Input Preview</h4></div>", unsafe_allow_html=True)
                st.image(img_boxed, use_container_width=True, caption="Detected face (largest)")

            with col_right:
                st.markdown("<div class='card'><h4 style='margin:0 0 10px 0;'>Prediction</h4></div>", unsafe_allow_html=True)

                if face_crop is None:
                    st.warning("No face detected. Please use a clearer image (frontal face, good lighting).")
                else:
                    label, probs = predict_stress(model, face_crop, classes)
                    conf = float(probs[classes.index(label)]) if label in classes else float(np.max(probs))
                    st.markdown(result_html(label, conf), unsafe_allow_html=True)
                    st.altair_chart(create_chart(classes, probs), use_container_width=True)

    # ==========================================
    # TAB 2 — WEBCAM SNAPSHOT
    # ==========================================
    with tab2:
        st.markdown("<div class='card'><h3 style='margin:0;'>Webcam Snapshot</h3><div class='muted'>Lightweight & stable. Take a photo, then run analysis.</div></div>", unsafe_allow_html=True)
        st.write("")

        shot = st.camera_input("Take a photo (webcam)", key="camera_input_tab2")

        if shot:
            img = Image.open(shot).convert("RGB")
            face_crop, img_boxed = detect_face(img)

            st.write("")
            col_left, col_right = st.columns([1.05, 1.0], gap="large")

            with col_left:
                st.markdown("<div class='card'><h4 style='margin:0 0 10px 0;'>Snapshot Preview</h4></div>", unsafe_allow_html=True)
                st.image(img_boxed, use_container_width=True, caption="Snapshot with face box (largest)")

            with col_right:
                st.markdown("<div class='card'><h4 style='margin:0 0 10px 0;'>Prediction</h4></div>", unsafe_allow_html=True)

                if face_crop is None:
                    st.warning("No face detected. Retake photo with frontal face & good lighting.")
                else:
                    label, probs = predict_stress(model, face_crop, classes)
                    conf = float(probs[classes.index(label)]) if label in classes else float(np.max(probs))
                    st.markdown(result_html(label, conf), unsafe_allow_html=True)
                    st.altair_chart(create_chart(classes, probs), use_container_width=True)

        else:
            st.markdown(
                "<div class='card-soft'><div class='muted'>Tip: If the camera doesn’t appear, refresh once and allow browser permissions.</div></div>",
                unsafe_allow_html=True
            )

    # ==========================================
    # TAB 3 — LIVE CAMERA (WEBRTC)
    # ==========================================
    with tab3:
        st.markdown(
            "<div class='card'><h3 style='margin:0;'>Live Camera (WebRTC)</h3>"
            "<div class='muted'>Stable real-time streaming. Inference is throttled to keep it smooth.</div></div>",
            unsafe_allow_html=True
        )
        st.write("")

        ctx = webrtc_streamer(
            key="stress-live",
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: StressVideoProcessor(model, classes, infer_interval_sec=infer_interval),
            async_processing=True,
        )

        st.write("")
        st.markdown("<div class='card-soft'><div class='muted'>If video is black/blank: allow camera permission, close other apps using camera, then refresh once.</div></div>", unsafe_allow_html=True)

        # (Optional) show last probabilities if processor exists
        if ctx.video_processor:
            vp = ctx.video_processor
            if getattr(vp, "_last_probs", None) is not None:
                st.write("")
                st.markdown("<div class='card'><h4 style='margin:0 0 10px 0;'>Latest Probabilities</h4></div>", unsafe_allow_html=True)
                st.altair_chart(create_chart(classes, vp._last_probs), use_container_width=True)

    # ==========================================
    # TAB 4 — DOCUMENTATION
    # ==========================================
    with tab4:
        st.markdown("<div class='card'><h3 style='margin:0;'>Documentation</h3><div class='muted'>A concise description suitable for a public demo page.</div></div>", unsafe_allow_html=True)
        st.write("")

        d1, d2 = st.columns([1, 1], gap="large")

        with d1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("#### How it works")
            st.markdown(
                """
                1. **Face Detection**: Haarcascade detects the largest face in the image/frame.  
                2. **Preprocessing**: Resize to 224×224 and normalize using ImageNet mean/std.  
                3. **CNN Inference**: ResNet-18 predicts class logits → **softmax** → probabilities.  
                4. **Result**: Highest probability class becomes the predicted stress level.
                """
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with d2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("#### Limitations & Ethics")
            st.markdown(
                """
                - This model is **data-driven** and may be sensitive to lighting, occlusion, pose, and dataset bias.  
                - Output is an **indication**, not a medical/psychological diagnosis.  
                - Consider adding **consent**, clear **privacy policy**, and safe messaging when publishing.
                """
            )
            st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown("<div class='card-soft'>", unsafe_allow_html=True)
        st.markdown("#### Privacy")
        st.markdown(
            """
            - The app runs inference locally on the server where Streamlit is hosted.  
            - Avoid storing user images by default. If logging is needed, add explicit opt-in consent.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # --- FOOTER ---
    st.write("")
    st.markdown(
        """
        <div class="card-soft" style="text-align:center;">
          <div class="tiny">
            Built with PyTorch & Streamlit • NeuroStress AI Demo • © 2025
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
