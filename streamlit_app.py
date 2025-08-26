import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import io
import difflib

# Optional import fallbacks for file extraction
# pip install pdfplumber python-docx PyPDF2
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    from docx import Document
except Exception:
    Document = None

try:
    import PyPDF2
except Exception:
    PyPDF2 = None


# ========== Streamlit page config ==========
st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== Styles ==========
st.markdown("""
<style>
.main-header {
    font-size: 2.2rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 1.2rem;
}
.metric-card {
    background-color: #f7f9fc;
    padding: .8rem 1rem;
    border-left: 4px solid #1f77b4;
    border-radius: .4rem;
}
.prediction-box {
    background: #e8f4fd;
    border: 2px solid #1f77b4;
    padding: 1rem;
    border-radius: .5rem;
}
.codebox {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    white-space: pre-wrap;
    background: #f4f6f8;
    border-radius: 6px;
    padding: 10px 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)


# ========== Load persisted components ==========
@st.cache_resource
def load_components():
    try:
        model = joblib.load('resume_classifier_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        return model, vectorizer, label_encoder, None
    except Exception as e:
        return None, None, None, str(e)


# ========== Text Cleaning (must match training) ==========
def clean_text(txt: str) -> str:
    clean = re.sub(r'http\S+', ' ', txt)
    clean = re.sub(r'RT|CC', ' ', clean)
    clean = re.sub(r'@\w+', ' ', clean)
    clean = re.sub(r'#\w+', ' ', clean)
    clean = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', clean)
    clean = re.sub(r'[^\x00-\x7f]', ' ', clean)
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean


def prepare_text_for_vectorizer(raw_text: str, vectorizer) -> str:
    """
    Prepare text in a way that best matches how the vectorizer was trained.
    If the TF-IDF vectorizer lowercases/tokens itself (default), avoid over-cleaning.
    """
    text = (raw_text or "").strip()
    if not text:
        return ""
    # Prefer letting TF-IDF handle tokenization/stopwords; only normalize case and whitespace
    lowercase = getattr(vectorizer, "lowercase", True)
    if lowercase:
        text = text.lower()
    # Light whitespace normalization; avoid stripping useful symbols the analyzer may expect
    text = re.sub(r"\s+", " ", text).strip()
    # Fallback: if vectorizer does not lowercase (unlikely), use our cleaner
    if not lowercase:
        text = clean_text(text)
    return text


# ========== Role hint extraction & mapping ==========
def extract_declared_role(raw_text: str) -> str | None:
    """
    Heuristically extract an explicitly declared job title from the top of the resume.
    Looks at the first ~12 non-empty lines and returns the most plausible role/title line.
    """
    if not raw_text:
        return None
    lines = [l.strip() for l in (raw_text.splitlines()[:20])]
    lines = [l for l in lines if l]
    candidates = []

    stop_headers = {"summary", "objective", "profile", "experience", "work experience", "skills", "education"}
    title_keywords = {"engineer", "developer", "manager", "analyst", "administrator", "scientist", "architect", "consultant", "specialist", "lead", "intern", "officer", "executive", "tester", "qa"}

    for line in lines[:12]:
        lower = line.lower()
        if lower in stop_headers:
            break
        # Skip lines that look like names only (two words, both capitalized) or sections
        if lower in stop_headers or lower.endswith(":"):
            continue
        # Prefer lines containing common title words
        if any(k in lower for k in title_keywords):
            # Remove separators like "-", "/" trailing qualifiers in parentheses
            cleaned = re.sub(r"[|,/\\]+", " ", line)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            # Avoid lines that are extremely long (likely sentences)
            if 2 <= len(cleaned.split()) <= 8:
                candidates.append(cleaned)

    if candidates:
        # Choose the shortest reasonable candidate (more likely the title)
        return sorted(candidates, key=lambda s: (len(s.split()), len(s)))[0]
    return None


def map_role_to_known_label(role_text: str, label_encoder) -> str | None:
    """
    Map a free-text role (e.g., "Network Engineer") to the closest known label from the encoder.
    Uses token overlap and difflib ratio to pick the best match.
    """
    classes = getattr(label_encoder, "classes_", None)
    if classes is None or role_text is None:
        return None

    role_norm = re.sub(r"\s+", " ", role_text.strip().lower())
    role_tokens = set(re.findall(r"[a-zA-Z0-9#+.-]+", role_norm))

    best_label = None
    best_score = 0.0
    for c in classes:
        c_norm = str(c).strip().lower()
        c_tokens = set(re.findall(r"[a-zA-Z0-9#+.-]+", c_norm))
        # Jaccard token similarity
        inter = len(role_tokens & c_tokens)
        union = len(role_tokens | c_tokens) or 1
        jaccard = inter / union
        # Character similarity
        ratio = difflib.SequenceMatcher(None, role_norm, c_norm).ratio()
        score = 0.6 * ratio + 0.4 * jaccard
        if score > best_score:
            best_score = score
            best_label = str(c)

    # Require a reasonable similarity to avoid wrong overrides
    if best_score >= 0.6:
        return best_label
    return None


# ========== Robust file text extraction ==========
def extract_text_from_file(uploaded_file) -> tuple[str, str]:
    """
    Returns (text, error_message). If error_message is not empty, text might be empty.
    """
    try:
        # TXT
        if uploaded_file.type == "text/plain":
            data = uploaded_file.read()
            try:
                return data.decode("utf-8", errors="ignore"), ""
            except Exception:
                try:
                    return data.decode("latin-1", errors="ignore"), ""
                except Exception:
                    return "", "Unable to decode TXT as UTF-8/Latin-1."

        # PDF (prefer pdfplumber, fallback PyPDF2)
        if uploaded_file.type == "application/pdf":
            # Try pdfplumber
            if pdfplumber is not None:
                try:
                    with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
                        text_chunks = []
                        for page in pdf.pages:
                            t = page.extract_text() or ""
                            if t.strip():
                                text_chunks.append(t)
                        text = "\n\n".join(text_chunks).strip()
                        if text:
                            return text, ""
                except Exception as e:
                    pass  # fallback PyPDF2 next

            # Fallback PyPDF2
            if PyPDF2 is not None:
                try:
                    uploaded_file.seek(0)
                    reader = PyPDF2.PdfReader(uploaded_file)
                    text = ""
                    for p in reader.pages:
                        part = p.extract_text() or ""
                        text += part + "\n"
                    text = text.strip()
                    if text:
                        return text, ""
                except Exception:
                    pass

            return "", "No extractable text found in PDF. It may be scanned or image-only."

        # DOCX
        if uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            if Document is None:
                return "", "python-docx not installed. Run: pip install python-docx"
            try:
                uploaded_file.seek(0)
                doc = Document(uploaded_file)
                text = "\n".join([p.text for p in doc.paragraphs]).strip()
                if text:
                    return text, ""
                return "", "No text found in DOCX file."
            except Exception as e:
                return "", f"Error reading DOCX: {e}"

        return "", "Unsupported file type. Upload TXT, PDF, or DOCX."

    except Exception as e:
        return "", f"Extraction error: {e}"


# ========== Prediction ==========
def predict_category(raw_text: str, model, vectorizer, label_encoder):
    """
    Returns dict with prediction info or dict with 'error' key.
    """
    if model is None or vectorizer is None or label_encoder is None:
        return {"error": "Model/vectorizer/encoder not loaded."}

    # Extract declared role and map to known label (for bias/assist)
    role_hint_text = extract_declared_role(raw_text)
    mapped_role_label = map_role_to_known_label(role_hint_text, label_encoder) if role_hint_text else None

    prepared = prepare_text_for_vectorizer(raw_text, vectorizer)
    if len(prepared) < 10:
        return {"error": "Extracted text is too short to classify. Try a different file."}

    try:
        # Bias the representation by repeating the detected role to help the model focus
        if mapped_role_label is not None:
            bias_text = (mapped_role_label + " ") * 8
            prepared_for_model = f"{bias_text}{prepared}"
        elif role_hint_text is not None:
            bias_text = (role_hint_text + " ") * 6
            prepared_for_model = f"{bias_text}{prepared}"
        else:
            prepared_for_model = prepared

        X = vectorizer.transform([prepared_for_model])
        # Ensure classifier has predict_proba
        predicted_class_value = None
        probs = None
        conf = None
        model_classes = getattr(model, "classes_", None)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx]) * 100.0
            predicted_class_value = model_classes[pred_idx] if model_classes is not None and len(model_classes) > pred_idx else pred_idx
        else:
            # fall back to predict which should return class labels matching training y
            predicted = model.predict(X)[0]
            predicted_class_value = predicted

        # Map predicted class to human-readable category
        category = str(predicted_class_value)
        if hasattr(label_encoder, "inverse_transform"):
            try:
                category = label_encoder.inverse_transform([predicted_class_value])[0]
            except Exception:
                try:
                    category = label_encoder.inverse_transform([int(predicted_class_value)])[0]
                except Exception:
                    category = str(predicted_class_value)

        # Build full probability table if available, aligning class order correctly
        prob_table = None
        top3 = None
        if probs is not None:
            prob_classes = model_classes if model_classes is not None else list(range(len(probs)))
            display_classes = []
            if hasattr(label_encoder, "inverse_transform"):
                try:
                    display_classes = label_encoder.inverse_transform(prob_classes)
                except Exception:
                    # If inverse_transform fails (e.g., already strings), just cast to str
                    display_classes = [str(c) for c in prob_classes]
            else:
                display_classes = [str(c) for c in prob_classes]

            prob_table = pd.DataFrame({
                "Category": display_classes,
                "Probability_%": (probs * 100.0).round(4)
            }).sort_values("Probability_%", ascending=False).reset_index(drop=True)

            # Compute top-3 suggestions for UI
            top3_df = prob_table.head(3).copy()
            top3 = list(zip(top3_df["Category"].tolist(), top3_df["Probability_%"].tolist()))

        return {
            "category": category,
            "confidence": conf,
            "probs": prob_table,
            "top3": top3,
            "role_hint": role_hint_text,
            "mapped_role_label": mapped_role_label
        }
    except Exception as e:
        return {"error": f"Prediction error: {e}"}


# ========== UI Components ==========
def render_header():
    st.markdown('<div class="main-header">🧠 AI Resume Screening System</div>', unsafe_allow_html=True)


def render_overview():
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><b>📊 Dataset</b><br>962 Resumes<br>25 Categories</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><b>🤖 Model</b><br>KNN (TF‑IDF)<br>High Accuracy</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><b>⚡ Features</b><br>PDF/DOCX/TXT Upload<br>Batch-ready</div>', unsafe_allow_html=True)


def render_file_demo(model, vectorizer, label_encoder):
    st.subheader("Quick Demo")
    demo_method = st.radio("Choose input method:", ["📁 File Upload", "📝 Paste Text"], horizontal=True)

    resume_text = ""
    file_name = ""

    if demo_method == "📁 File Upload":
        up = st.file_uploader("Upload Resume (TXT, PDF, DOCX)", type=["txt", "pdf", "docx"], key="demo_upl")
        if up is not None:
            file_name = up.name
            text, err = extract_text_from_file(up)
            if err:
                st.warning(err)
            resume_text = text or ""

            st.markdown("**File Preview:**")
            if resume_text.strip():
                # Show first 1500 chars for performance
                preview = resume_text[:1500] + ("..." if len(resume_text) > 1500 else "")
                st.markdown(f"<div class='codebox'>{preview}</div>", unsafe_allow_html=True)
            else:
                st.info("No previewable text extracted (scanned PDFs usually need OCR).")

    else:
        resume_text = st.text_area("Paste resume content:", height=220, placeholder="Paste resume text here...")

    if st.button("🔍 Classify"):
        if not resume_text.strip():
            st.warning("No text to classify.")
            return

        with st.spinner("Analyzing..."):
            result = predict_category(resume_text, model, vectorizer, label_encoder)

        if "error" in result:
            st.error(result["error"])
            return

        st.markdown("<div class='prediction-box'>", unsafe_allow_html=True)
        st.markdown("### 🎯 Prediction Result")
        if file_name:
            st.write(f"File: {file_name}")
        st.write(f"Category: {result['category']}")
        if result.get("role_hint") or result.get("mapped_role_label"):
            st.write("Detected role hint:")
            st.write(f"- Text: {result.get('role_hint') or '—'}")
            st.write(f"- Mapped: {result.get('mapped_role_label') or '—'}")
        if result["confidence"] is not None:
            st.write(f"Confidence: {result['confidence']:.2f}%")
            st.progress(min(max(result["confidence"]/100.0, 0.0), 1.0))
        if result.get("top3"):
            st.write("Top suggestions:")
            for c, p in result["top3"]:
                st.write(f"- {c}: {p:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

        # Optional: Full probability table in expander (not shown by default)
        if result.get("probs") is not None:
            with st.expander("Show probability details (optional)"):
                st.dataframe(result["probs"], use_container_width=True)


def render_classifier(model, vectorizer, label_encoder):
    st.subheader("Resume Classifier")

    method = st.radio("Choose input method:", ["📝 Text Input", "📁 File Upload"], horizontal=True)

    text_data = ""
    file_name = ""

    if method == "📝 Text Input":
        text_data = st.text_area("Paste resume content:", height=260)
    else:
        up = st.file_uploader("Upload Resume (TXT, PDF, DOCX)", type=["txt", "pdf", "docx"])
        if up is not None:
            file_name = up.name
            text, err = extract_text_from_file(up)
            if err:
                st.warning(err)
            text_data = text or ""
            st.write("**File Preview:**")
            if text_data.strip():
                preview = text_data[:1500] + ("..." if len(text_data) > 1500 else "")
                st.markdown(f"<div class='codebox'>{preview}</div>", unsafe_allow_html=True)
            else:
                st.info("No previewable text extracted. Try TXT or a selectable-text PDF.")

    if st.button("🔎 Predict"):
        if not text_data.strip():
            st.warning("No text to classify.")
            return

        with st.spinner("Predicting..."):
            result = predict_category(text_data, model, vectorizer, label_encoder)

        if "error" in result:
            st.error(result["error"])
            return

        st.markdown("<div class='prediction-box'>", unsafe_allow_html=True)
        st.markdown("### 🎯 Classification")
        if file_name:
            st.write(f"File: {file_name}")
        st.write(f"Category: {result['category']}")
        if result.get("role_hint") or result.get("mapped_role_label"):
            st.write("Detected role hint:")
            st.write(f"- Text: {result.get('role_hint') or '—'}")
            st.write(f"- Mapped: {result.get('mapped_role_label') or '—'}")
        if result["confidence"] is not None:
            st.write(f"Confidence: {result['confidence']:.2f}%")
            st.progress(min(max(result["confidence"]/100.0, 0.0), 1.0))
        if result.get("top3"):
            st.write("Top suggestions:")
            for c, p in result["top3"]:
                st.write(f"- {c}: {p:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

        if result.get("probs") is not None:
            with st.expander("Show probability details (optional)"):
                st.dataframe(result["probs"], use_container_width=True)


# ========== App ==========
def main():
    render_header()
    model, vectorizer, label_encoder, load_err = load_components()
    if load_err:
        st.error(f"Failed to load model/vectorizer/encoder: {load_err}")
        st.info("Ensure files exist in the working directory: resume_classifier_model.pkl, tfidf_vectorizer.pkl, label_encoder.pkl")
        return

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to:", ["🏠 Home", "📄 Classifier"], index=0)

    if page == "🏠 Home":
        render_overview()
        st.markdown("---")
        render_file_demo(model, vectorizer, label_encoder)
    else:
        render_classifier(model, vectorizer, label_encoder)


if __name__ == "__main__":
    main()