import streamlit as st
import pandas as pd
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import os
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from utils.video_utils import analyze_video
import datetime
try:
    import tensorflow as tf
except ImportError:
    tf = None
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
# Set page config
st.set_page_config(page_title="Disaster Misinformation Verifier", page_icon="D", layout="wide")

# Styling
st.markdown("""
<style>
    /* Premium Background with subtle gradient */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        background-attachment: fixed;
    }
    
    /* Animation for smooth loading */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stTab, .stMarkdown, .stImage, .stVideo, .stMetric, .stDataFrame {
        animation: fadeIn 0.6s ease-out forwards;
    }

    /* Glassmorphism Card Effect */
    .stMetric, .report-card, div[data-testid="stExpander"], .stInfo, .stSuccess, .stWarning, .stError, .stDataFrame {
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.4) !important;
        background-color: rgba(255, 255, 255, 0.7) !important;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.1) !important;
        padding: 20px !important;
    }
    
    /* Elegant Sidebar-less Header */
    .main-title {
        background: linear-gradient(90deg, #1a365d, #2b6cb0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    .sub-title {
        color: #4a5568;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
        letter-spacing: 0.05em;
    }

    /* Buttons with Glow Effect */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.8em;
        background: linear-gradient(90deg, #2b6cb0, #4299e1);
        color: white;
        font-weight: 700;
        border: none;
        box-shadow: 0 4px 15px rgba(66, 153, 225, 0.4);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 8px 25px rgba(66, 153, 225, 0.6);
        background: linear-gradient(90deg, #2c5282, #3182ce);
    }

    /* Tabs Refinement */
    .stTabs [data-baseweb="tab-list"] {
        padding: 8px;
        background-color: rgba(255, 255, 255, 0.3);
        border-radius: 16px;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 12px 24px;
        font-size: 1rem;
    }
    
    /* Specific section headers */
    h2, h3 {
        color: #2d3748;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 8px;
        margin-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Logging ---
def log_verification(v_type, content, result, confidence):
    log_file = "logs/verification_logs.csv"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_entry = pd.DataFrame([[timestamp, v_type, content, result, confidence]], 
                             columns=["Timestamp", "Type", "Content", "Result", "Confidence"])
    
    if not os.path.isfile(log_file):
        new_entry.to_csv(log_file, index=False)
    else:
        new_entry.to_csv(log_file, mode='a', header=False, index=False)

# --- NLP Setup ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    # text = re.sub(r'\d+', '', text)
    return text.strip()

def preprocess_text(text):
    text = clean_text(text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [w for w in tokens if w not in stop_words]
    return " ".join(filtered_tokens)

@st.cache_resource
def load_nlp_model():
    # Force reload v6 (Anti-Misinformation / Rumor detection)
    try:
        model = joblib.load('models/disaster_model.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        return model, vectorizer
    except Exception as e:
        print(f"NLP Load Error: {e}")
        return None, None

def predict_text(text, model, vectorizer):
    if not model or not vectorizer:
        return "Model not loaded", 0.0
    processed_text = preprocess_text(text)
    vectorized = vectorizer.transform([processed_text])
    prediction = model.predict(vectorized)[0]
    prob = model.predict_proba(vectorized)[0]
    label = "Real Disaster" if prediction == 1 else "Not a Disaster"
    return label, prob[prediction]

# --- Image Setup ---
@st.cache_resource
def load_image_model():
    if tf is None: return None, None
    try:
        if os.path.exists('models/disaster_image_model.keras'):
            model = tf.keras.models.load_model('models/disaster_image_model.keras')
        else:
            model = tf.keras.models.load_model('models/disaster_image_model.h5')
        
        with open('models/image_classes.txt', 'r') as f:
            classes = [line.strip() for line in f.readlines()]
        return model, classes
    except Exception as e:
        print(f"Image Model Load Error: {e}")
        return None, None

@st.cache_resource
def load_ai_detector():
    """
    Loads the specialized deep learning model that detects AI vs Real images.
    """
    path = 'models/ai_detector_model.keras'
    if os.path.exists(path):
        try:
            return tf.keras.models.load_model(path)
        except:
            return None
    return None

def predict_ai_gen(image, detector):
    """
    Predicts if an image is AI-generated using the binary CNN model.
    """
    if not detector:
        return 0.5 # Unknown/Inconclusive if model not trained
    try:
        img = image.resize((128, 128))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        img_array /= 255.0
        
        prob = detector.predict(img_array)[0][0] # High score (1.0) means AI
        return float(prob) 
    except:
        return 0.5

def check_metadata(image_path):
    """
    Scans image metadata for AI-related keywords and tools.
    """
    try:
        img = Image.open(image_path)
        info = img.info
        ai_markers = ['AI', 'DALL-E', 'Midjourney', 'Stable Diffusion', 'Generative', 'Adobe Firefly', 'Flux']
        
        # Check in the info dictionary strings
        info_str = str(info).lower()
        for marker in ai_markers:
            if marker.lower() in info_str:
                return True, marker
                
        return False, None
    except:
        return False, None

def analyze_noise(image_path):
    """
    Analyzes noise variance. AI images often have unnaturally uniform 
    noise compared to real sensors.
    """
    try:
        img = cv2.imread(image_path)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calculate Laplacian variance (measure of focus/sharpness/noise)
        lap_var = cv2.Laplacian(img_gray, cv2.CV_64F).var()
        
        # AI images are often "too sharp" or "smoothly noisy" 
        # Real high-res photos usually fall in a specific range
        # We also check for 'ringing' artifacts common in AI upscaling
        return lap_var
    except:
        return 0

def analyze_color_anomalies(image_path):
    """
    Checks for suspicious color channel patterns typical of AI generation.
    """
    try:
        img = cv2.imread(image_path)
        # Check standard deviation of color channels
        # AI often has 'perfect' color balance or specific oversaturation
        b, g, r = cv2.split(img)
        diff = np.abs(np.mean(r) - np.mean(b))
        return diff
    except:
        return 0

def analyze_fft(image_path):
    """
    Intense Spectral Analysis using Fast Fourier Transform. 
    Detects periodic artifacts and grid patterns common in AI-generated images.
    """
    try:
        img = cv2.imread(image_path, 0)
        dft = np.fft.fft2(img)
        dft_shift = np.fft.fftshift(dft)
        
        # Calculate Power Spectrum
        magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)
        
        # In real photos, high frequency (edges of spectrum) is chaotic noise. 
        # In AI photos, there are often 'hot spikes' or symmetry in the high frequency zones.
        h, w = magnitude_spectrum.shape
        center_y, center_x = h // 2, w // 2
        
        # Sample high-frequency corners (proportionally to image size)
        cy, cx = max(1, h // 10), max(1, w // 10)
        corners = [
            magnitude_spectrum[0:cy, 0:cx],
            magnitude_spectrum[0:cy, w-cx:w],
            magnitude_spectrum[h-cy:h, 0:cx],
            magnitude_spectrum[h-cy:h, w-cx:w]
        ]
        
        # High-frequency mean
        hf_mean = np.mean(corners)
        
        # Low-frequency center mean
        lf_center = magnitude_spectrum[center_y-cy:center_y+cy, center_x-cx:center_x+cx]
        lf_mean = np.mean(lf_center)
        
        # Normalize: High energy at the edges relative to the center is the real AI marker
        # In real photos, center is MUCH hotter than corners. 
        # In AI fakes, the ratio is narrower because of artificial sharpening/upsampling.
        spectral_ratio = (hf_mean / lf_mean) * 100
        return spectral_ratio
    except:
        return 0

def get_ela(image_path, quality=90):
    """
    Performs Error Level Analysis to detect digital manipulation.
    """
    temp_filename = "temp_ela.jpg"
    ela_filename = "ela_map.jpg"
    
    # Save image at specific quality
    image = Image.open(image_path).convert('RGB')
    image.save(temp_filename, 'JPEG', quality=quality)
    
    temp_image = Image.open(temp_filename)
    
    # Calculate difference between original and re-compressed
    ela_image = ImageChops.difference(image, temp_image)
    
    # Scale the difference for visibility
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1
    scale = 255.0 / max_diff
    
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    
    # Calculate suspect score (mean brightness of ELA map)
    # Higher mean usually indicates more manipulation artifacts
    ela_array = np.array(ela_image)
    suspect_score = np.mean(ela_array)
    
    # Clean up
    if os.path.exists(temp_filename):
        os.remove(temp_filename)
        
    return ela_image, suspect_score

def predict_image(image, model, classes):
    if not model:
        return "Model not ready", 0.0, False
    img = image.resize((64, 64))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array /= 255.0
    
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    label = classes[class_idx]
    confidence = predictions[0][class_idx]
    
    # Define disaster categories
    disaster_cats = ['drought', 'earthquake', 'land_slide', 'urban_fire', 'water_disaster', 'wild_fire']
    
    # Apply Confidence Guard (Thresholding)
    THRESHOLD = 0.65
    
    if label in disaster_cats and confidence >= THRESHOLD:
        is_real = True
    elif label in disaster_cats and confidence < THRESHOLD:
        label = "Inconclusive / Low Confidence"
        is_real = False
    else:
        is_real = False
        
    return label, confidence, is_real

# --- App Layout ---
st.markdown('<h1 class="main-title">AI Disaster Misinformation Verifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Automated verification of disaster reports across Text, Images, and Videos.</p>', unsafe_allow_html=True)

tab0, tab1, tab2, tab3, tab4 = st.tabs(["Home", "Tweet Analysis", "Image Verification", "Video Analysis", "Dashboard"])

with tab0:
    st.header("Project Overview")
    st.info("""
    **Mission:** The AI Disaster Misinformation Verifier is an Artificial Intelligence–based system that detects fake or misleading news during disasters like floods or earthquakes, especially on social media.
    """)
    
    st.markdown("""
    ### Core Capabilities
    - **Natural Language Processing (NLP):** Analyzes the text of posts to distinguish real emergency reports from typical social media slang.
    - **Computer Vision (CV):** Checks whether attached images or videos are genuine evidence or faked/reused from old events.
    - **Forensic Verification:** Performs Error Level Analysis (ELA) to detect digital manipulation and AI-generated content.
    - **Source Credibility Evaluation:** Assesses the reliability of information based on automated pattern detection.

    ### Main Goal
    The primary objective is to **reduce fake news and misinformation during disasters using AI and Python**, providing a result showing whether the post is real, fake, or misleading, along with a confidence percentage.

    ---
    ### Quick Start Guide
    *   **Tweet Analysis:** Paste a tweet to check if it's a real emergency report or non-disaster content.
    *   **Image/Video Verification:** Upload a file to see if the visual content matches known disaster patterns and passes authenticity checks.
    *   **Dashboard:** Monitor the system's performance metrics and verification history.
    """)
    
    st.success("Navigate through the tabs above to begin verifying content.")

with tab1:
    st.header("Text Analysis Module (NLP)")
    
    # Initialize session state for tweet input if not already present
    if 'tweet_area' not in st.session_state:
        st.session_state.tweet_area = ""

    def clear_tweet():
        st.session_state.tweet_area = ""

    tweet_input = st.text_area("Paste tweet content here:", 
                               placeholder="e.g., Heavy flooding reported in the city center...",
                               key="tweet_area")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        verify_btn = st.button("Verify Tweet")
    
    with col2:
        clear_btn = st.button("Clear Input", on_click=clear_tweet)

    if verify_btn:
        if tweet_input:
            model, vec = load_nlp_model()
            label, conf = predict_text(tweet_input, model, vec)
            
            st.subheader("AI Verification Report")
            if "Real" in label:
                st.success(f"Classification: **{label}**")
            else:
                st.info(f"Classification: **{label}**")
            st.progress(conf)
            st.write(f"Confidence Level: {conf:.2%}")
            log_verification("Tweet", tweet_input[:100], label, conf)
        else:
            st.warning("Please enter text to analyze.")

with tab2:
    st.header("Image Verification Module")
    uploaded_file = st.file_uploader("Upload an image from the scene:", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", width=300)
        
        if st.button("Analyze & Verify Image"):
            model, classes = load_image_model()
            if model:
                # Save temporarily for ELA
                temp_path = "temp_auth_check.jpg"
                img.save(temp_path, "JPEG", quality=100)
                
                label, conf, is_real = predict_image(img, model, classes)
                
                col_res1, col_res2 = st.columns(2)
                
                with col_res1:
                    st.subheader("AI Verification Report")
                    
                    # 1. Disaster Classification
                    if is_real:
                        st.error(f"**Disaster Type:** {label.replace('_', ' ').title()}")
                    elif "Inconclusive" in label:
                        st.info(f"**Disaster Type:** {label}")
                    else:
                        st.success(f"**Disaster Type:** {label.replace('_', ' ').title()}")
                    
                    # 2. Confidence & AI Score
                    st.write(f"**Pattern Confidence:** {conf:.2%}")
                    
                    detector = load_ai_detector()
                    ai_prob = predict_ai_gen(img, detector)

                    # Final Verdict Badge (Keep it simple)
                    if ai_prob > 0.7:
                        st.error("❌ **FAKE / AI-GENERATED**")
                    elif ai_prob < 0.3:
                        st.success("✅ **AUTHENTIC PHOTOGRAPH**")
                    else:
                        st.warning("⚠️ **SUSPICIOUS / UNCERTAIN**")

                    # Calculate forensics silently for the expander
                    noise_score = analyze_noise(temp_path)
                    color_diff = analyze_color_anomalies(temp_path)
                    ela_img, suspect_score = get_ela(temp_path)
                    spectral_score = analyze_fft(temp_path)
                    is_ai_metadata, ai_tool = check_metadata(temp_path)

                    st.markdown("---")
                    
                    with st.expander("🔬 View Detailed Forensic Metadata"):
                        st.write(f"**AI Density Score:** {ai_prob:.2%}")
                        st.image(ela_img, caption="Forensic Error Level Analysis Map", width=300)
                
                log_verification("Image", uploaded_file.name, label, conf)
                
                # Cleanup
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            else:
                st.info("Verification engine is initializing. Please wait.")

with tab3:
    st.header("Video Analysis Module")
    video_file = st.file_uploader("Upload video clip:", type=["mp4", "mov", "avi"])
    
    if video_file:
        # Constrain video width using a smaller column
        v_col1, v_col2, v_col3 = st.columns([1, 1, 1])
        with v_col1:
            st.video(video_file)
        
        # Save temp file for CV2
        temp_video_path = "temp_video.mp4"
        with open(temp_video_path, "wb") as f:
            f.write(video_file.read())
            
        if st.button("Deep Scan Video"):
            model, classes = load_image_model()
            detector = load_ai_detector()
            
            if model:
                with st.spinner("Scanning video frames for patterns & deepfake markers..."):
                    label, conf, is_real, ai_prob = analyze_video(temp_video_path, model, classes, detector)
                
                v_res1, v_res2 = st.columns(2)
                
                with v_res1:
                    st.subheader("AI Verification Report")
                    if is_real:
                        st.error(f"**Disaster Type:** {label.replace('_', ' ').title()}")
                    elif "Inconclusive" in label:
                        st.info(f"**Disaster Type:** {label}")
                    else:
                        st.success(f"**Disaster Type:** {label.replace('_', ' ').title()}")
                    
                    st.write(f"**Pattern Confidence:** {conf:.2%}")

                    # Final Verdict Badge
                    if ai_prob > 0.6:
                        st.error("❌ **FAKE / DEEPFAKE**")
                    elif ai_prob < 0.2:
                        st.success("✅ **AUTHENTIC RECORDING**")
                    else:
                        st.warning("⚠️ **SUSPICIOUS**")
                
                log_verification("Video", video_file.name, label, conf)
            else:
                st.info("Video classification engine is initializing. Please wait.")
        
        # Cleanup
        if os.path.exists(temp_video_path):
            pass # Keep it for the session or delete later

with tab4:
    st.header("Overall Credibility Dashboard")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Dataset Stats")
        st.metric("Total Training Tweets", "11,380")
        st.metric("Total Disaster Images", "4,876")
        st.metric("Video Samples", "13")
        
        st.write("### Module Status")
        st.info("NLP Module: Active  \nImage Module: Active  \nVideo Module: Building  \nUser Interface: Active")
        
    with col2:
        st.write("### Verification History")
        if os.path.exists("logs/verification_logs.csv"):
            logs = pd.read_csv("logs/verification_logs.csv")
            st.dataframe(logs.tail(5), width='stretch')
        else:
            st.info("No verifications logged yet.")
