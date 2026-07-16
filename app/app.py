import streamlit as st
import joblib
import re
from scipy.sparse import hstack, csr_matrix
from lime.lime_text import LimeTextExplainer

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡️", layout="centered")

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
    .main { background: linear-gradient(180deg, #f8f9fc 0%, #ffffff 100%); }
    .title-container {
        background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
        padding: 2rem 2rem 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(79, 70, 229, 0.25);
    }
    .title-container h1 { color: white; margin: 0; font-size: 2.2rem; }
    .title-container p { color: #E0E7FF; margin: 0.3rem 0 0 0; font-size: 1rem; }
    .stTextArea textarea { border-radius: 10px; border: 2px solid #E5E7EB; font-size: 0.95rem; }
    .stTextArea textarea:focus { border-color: #7C3AED; }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
        border: none; border-radius: 10px; font-weight: 600; padding: 0.6rem 1.2rem;
    }
    div.stButton > button[kind="secondary"] { border-radius: 10px; }
    .result-card {
        padding: 1.5rem; border-radius: 14px; margin-top: 1rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }
    .phishing-card { background: #FEF2F2; border-left: 5px solid #EF4444; }
    .legit-card { background: #F0FDF4; border-left: 5px solid #22C55E; }
    section[data-testid="stSidebar"] {
        background: #1E1B4B;
    }
    section[data-testid="stSidebar"] * { color: #E0E7FF !important; }
</style>
""", unsafe_allow_html=True)

# ---------- LOAD MODELS ----------
@st.cache_resource
def load_models():
    models = {"Random Forest (recommended)": joblib.load('random_forest_model.pkl')}
    try:
        models["XGBoost"] = joblib.load('xgboost_model.pkl')
    except FileNotFoundError:
        pass
    models["Logistic Regression"] = joblib.load('logistic_regression_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    scaler = joblib.load('feature_scaler.pkl')
    return models, tfidf, scaler

models, tfidf, scaler = load_models()

# ---------- FEATURE FUNCTIONS ----------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s.,!?@/:-]', '', text)
    return text.strip()

def count_urls(text):
    return len(re.findall(r'\b(?:http|www)\S*', text))

suspicious_keywords = [
    'verify your account', 'urgent', 'click here', 'suspended', 'password',
    'confirm your identity', 'update your information', 'limited time',
    'act now', 'bank account', 'security alert', 'unauthorized',
    'winner', 'congratulations', 'claim your'
]

def has_suspicious_keywords(text):
    return int(any(kw in text for kw in suspicious_keywords))

def avg_url_length(text):
    urls = re.findall(r'\b(?:http|www)\S*', text)
    return sum(len(u) for u in urls) / len(urls) if urls else 0

def digit_count(text):
    return sum(c.isdigit() for c in text)

def word_count(text):
    return len(text.split())

def get_features(email_text):
    cleaned = clean_text(email_text)
    tfidf_features = tfidf.transform([cleaned])
    manual = [[count_urls(cleaned), has_suspicious_keywords(cleaned),
               avg_url_length(cleaned), digit_count(cleaned), word_count(cleaned)]]
    manual_scaled = scaler.transform(csr_matrix(manual))
    return hstack([tfidf_features, manual_scaled]), manual[0]

# ---------- URDU DETECTION (limitation warning, not a prediction feature) ----------
# Only Roman-Urdu-distinctive words/phrases are included here — deliberately
# excludes any word that is also common English (e.g. "suspend", "winner",
# "scheme"), since those caused false positives on genuine English text.
urdu_suspicious_keywords = [
    'apka', 'aapka', 'apki', 'karein', 'kijiye', 'foran', 'fori', 'turant',
    'tasdeeq', 'mubarak', 'inaam', 'jeeta', 'rupay', 'ghante', 'jayega',
    'ho gaya', 'maloomat', 'shukriya', 'cnic number', 'jazzcash', 'easypaisa',
    'warna', 'abhi', 'jaldi karein', 'account band',
    'اکاؤنٹ', 'تصدیق کریں', 'انعام', 'مبارک ہو', 'فوری', 'پاسورڈ',
    'فوراً', 'بلاک', 'معطل'
]

URDU_SCRIPT_PATTERN = re.compile(r'[\u0600-\u06FF]')

def contains_urdu_signal(text):
    """Flags text that looks like Urdu/Roman-Urdu, which the primary
    English-trained model was not built to handle reliably. Keyword list
    intentionally avoids English-overlapping words to prevent false positives."""
    text_lower = str(text).lower()
    has_urdu_script = bool(URDU_SCRIPT_PATTERN.search(text))
    has_roman_urdu_keyword = any(kw.lower() in text_lower for kw in urdu_suspicious_keywords)
    return has_urdu_script or has_roman_urdu_keyword

# ---------- LIME EXPLAINER ----------
lime_explainer = LimeTextExplainer(class_names=['Legitimate', 'Phishing'])

def make_predict_fn(model):
    """Builds a predict_proba function LIME can call with raw text,
    routing it through the exact same feature pipeline as the app."""
    def predict_fn(texts):
        cleaned = [clean_text(t) for t in texts]
        tfidf_feats = tfidf.transform(cleaned)
        manual = [[count_urls(c), has_suspicious_keywords(c),
                   avg_url_length(c), digit_count(c), word_count(c)] for c in cleaned]
        manual_scaled = scaler.transform(csr_matrix(manual))
        combined = hstack([tfidf_feats, manual_scaled])
        return model.predict_proba(combined)
    return predict_fn

# ---------- HEADER ----------
st.markdown("""
<div class="title-container">
    <h1>🛡️ Phishing Email Detector</h1>
    <p>ML-based email classification using TF-IDF, engineered features, and ensemble models</p>
</div>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
model_stats = {
    "Random Forest (recommended)": ("97.8%", "98%"),
    "XGBoost": ("97.2%", "98%"),
    "Logistic Regression": ("95.2%", "96%"),
}

with st.sidebar:
    st.header("⚙️ Settings")
    model_choice = st.selectbox("Choose model", list(models.keys()))
    st.markdown("---")
    st.subheader("📊 Model Performance")
    acc, rec = model_stats[model_choice]
    st.metric("Accuracy", acc)
    st.metric("Phishing Recall", rec)
    st.markdown("---")
    st.caption("Trained on 82,000+ emails from combined public phishing datasets (Kaggle).")

# ---------- SAMPLE EMAIL LOADING (callback-based) ----------
PHISHING_SAMPLE = ("Dear customer, your account has been suspended due to unusual activity. "
    "Click here to verify your identity immediately or your account will be permanently "
    "closed within 24 hours. http://secure-bankverify-login.com")
LEGIT_SAMPLE = ("Hi team, just a reminder that our weekly sync is moved to 3pm tomorrow. "
    "Please review the attached agenda before the meeting. Thanks, Sarah")

if "email_input" not in st.session_state:
    st.session_state.email_input = ""

def load_phishing_sample():
    st.session_state.email_input = PHISHING_SAMPLE

def load_legit_sample():
    st.session_state.email_input = LEGIT_SAMPLE

def clear_email():
    st.session_state.email_input = ""

with st.expander("💡 Try a sample email"):
    c1, c2 = st.columns(2)
    with c1:
        st.button("⚠️ Load phishing example", use_container_width=True, on_click=load_phishing_sample)
    with c2:
        st.button("✅ Load legitimate example", use_container_width=True, on_click=load_legit_sample)

st.markdown("##### 📧 Paste email content below")
email_text = st.text_area(
    "Email text", height=200, key="email_input", label_visibility="collapsed",
    placeholder="Paste the full email text here (subject, body, links, etc.)..."
)

col1, col2 = st.columns([1, 4])
with col1:
    check_clicked = st.button("🔍 Check Email", type="primary", use_container_width=True)
with col2:
    st.button("🗑️ Clear", use_container_width=False, on_click=clear_email)

# ---------- PREDICTION ----------
if check_clicked:
    if not email_text or email_text.strip() == "":
        st.warning("⚠️ Please paste some email text first.")
    else:
        with st.spinner("Analyzing email..."):
            final_features, manual_feats = get_features(email_text)
            model = models[model_choice]
            prediction = model.predict(final_features)[0]
            probability = model.predict_proba(final_features)[0]

        if prediction == 1:
            confidence = probability[1] * 100
            st.markdown(f"""
            <div class="result-card phishing-card">
                <h3>⚠️ Likely PHISHING</h3>
                <p>Confidence: <b>{confidence:.1f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
        else:
            confidence = probability[0] * 100
            st.markdown(f"""
            <div class="result-card legit-card">
                <h3>✅ Likely LEGITIMATE</h3>
                <p>Confidence: <b>{confidence:.1f}%</b></p>
            </div>
            """, unsafe_allow_html=True)

        st.progress(int(confidence))

        # Warn if the model likely wasn't equipped to handle this input reliably
        if contains_urdu_signal(email_text):
            st.warning(
                "⚠️ **Limited reliability notice**: this email appears to contain Urdu or "
                "Roman-Urdu text. The selected model was trained exclusively on English-language "
                "emails, so this prediction may not be accurate. A separate Urdu keyword-based "
                "detector (evaluated independently, see README) is better suited for this content "
                "but is not yet integrated into live predictions."
            )

        with st.expander("🔎 See detected features"):
            fcol1, fcol2, fcol3 = st.columns(3)
            fcol1.metric("URLs found", manual_feats[0])
            fcol2.metric("Suspicious phrases", "Yes" if manual_feats[1] else "No")
            fcol3.metric("Word count", manual_feats[4])

        # ---------- LIME EXPLANATION (directional, works for all models) ----------
        with st.expander("🧠 Why did the model decide this? (word-level explanation)"):
            with st.spinner("Computing explanation..."):
                predict_fn = make_predict_fn(model)
                exp = lime_explainer.explain_instance(
                    email_text,
                    predict_fn,
                    num_features=8,
                    num_samples=300,
                    labels=[1]  # always explain contribution toward the "Phishing" class
                )
                contributions = exp.as_list(label=1)

            if contributions:
                st.caption("🔴 Red = pushes toward **Phishing** · 🟢 Green = pushes toward **Legitimate**")
                for word, weight in contributions:
                    if weight > 0:
                        st.markdown(f"🔴 **{word}** — pushes toward phishing (+{weight:.3f})")
                    else:
                        st.markdown(f"🟢 **{word}** — pushes toward legitimate ({weight:.3f})")
                    bar_val = min(abs(weight) * 10, 1.0)
                    st.progress(bar_val)
            else:
                st.caption("No significant words found to explain this prediction.")

st.markdown("---")
st.caption("Built with Scikit-learn + Streamlit · Random Forest, XGBoost & Logistic Regression · Explainability via LIME")