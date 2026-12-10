import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import joblib
from pathlib import Path
from datetime import datetime

from crop_guidance import crop_guidance, TREATMENT_SAFETY
from language_translations import get_translation, get_guidance_translation, get_treatment_safety


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="PlantPulse AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "rice_mobilenetv2_finetuned.keras"
ENCODER_PATH = PROJECT_DIR / "rice_label_encoder.pkl"


# ---------------------------------------------------------
# LOAD MODEL AND ENCODER
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_encoder():
    loaded_model = tf.keras.models.load_model(MODEL_PATH)
    loaded_encoder = joblib.load(ENCODER_PATH)
    return loaded_model, loaded_encoder


model, label_encoder = load_model_and_encoder()


# ---------------------------------------------------------
# LANGUAGE HELPERS
# ---------------------------------------------------------
language_options = {
    "English": "en",
    "తెలుగు": "te",
    "हिन्दी": "hi"
}

selected_language = st.sidebar.selectbox(
    "🌐 Select language / భాషను ఎంచుకోండి / भाषा चुनें",
    options=list(language_options.keys())
)
lang = language_options[selected_language]


# Fallback text is used only if a key is not present in the
# language_translations.py file.
FALLBACK_TEXT = {
    "en": {
        "welcome": "Smart Rice Crop Health Assistant",
        "tagline": "Upload a rice crop image to receive a preliminary AI prediction and practical crop-care guidance.",
        "upload_title": "Analyse your rice crop",
        "upload_help": "Choose a clear JPG, JPEG or PNG image of a rice leaf or plant.",
        "analysis": "Crop health analysis",
        "prediction": "Predicted category",
        "confidence": "Model confidence",
        "confidence_note": "This score reflects the model's prediction. It is not a guarantee of diagnostic accuracy.",
        "uncertain": "The model is uncertain about this prediction. Try a clearer image and seek confirmation from an agricultural expert.",
        "scientific": "Scientific name",
        "symptoms": "Visible symptoms",
        "causes": "Possible causes",
        "management": "Recommended management",
        "prevention": "Prevention",
        "productivity": "Crop productivity suggestions",
        "treatment": "Treatment information",
        "safety": "Pesticide and treatment safety",
        "safety_warning": "Do not apply a pesticide based only on this image prediction. Confirm the pest or disease first.",
        "expert": "For Telangana-specific advice, consult PJTSAU, your local Agriculture Officer or Krishi Vigyan Kendra (KVK).",
        "history": "Recent analysis history",
        "no_history": "Your analysis history will appear here after you analyse an image.",
        "clear_history": "Clear history",
        "footer": "PlantPulse AI provides preliminary image-based predictions and general crop guidance. Confirm the diagnosis with an agricultural expert before treatment decisions.",
        "image_preview": "Uploaded crop image",
        "not_available": "Guidance for this category is not available yet.",
        "healthy_note": "No pesticide is recommended for a healthy prediction. Continue routine crop monitoring."
    },
    "te": {
        "welcome": "మీ వరి పంట ఆరోగ్యానికి స్మార్ట్ సహాయకుడు",
        "tagline": "వరి పంట చిత్రాన్ని అప్‌లోడ్ చేసి ప్రాథమిక AI అంచనా మరియు పంట సంరక్షణ సూచనలు పొందండి.",
        "upload_title": "మీ వరి పంటను పరిశీలించండి",
        "upload_help": "వరి ఆకు లేదా మొక్కకు సంబంధించిన స్పష్టమైన JPG, JPEG లేదా PNG చిత్రాన్ని ఎంచుకోండి.",
        "analysis": "పంట ఆరోగ్య విశ్లేషణ",
        "prediction": "అంచనా వేసిన వర్గం",
        "confidence": "మోడల్ అంచనా స్థాయి",
        "confidence_note": "ఈ శాతం మోడల్ అంచనాను మాత్రమే సూచిస్తుంది. ఇది వ్యాధి నిర్ధారణకు హామీ కాదు.",
        "uncertain": "ఈ అంచనాపై మోడల్‌కు పూర్తి నమ్మకం లేదు. స్పష్టమైన చిత్రాన్ని అప్‌లోడ్ చేసి వ్యవసాయ నిపుణుడితో నిర్ధారించుకోండి.",
        "scientific": "శాస్త్రీయ పేరు",
        "symptoms": "కనిపించే లక్షణాలు",
        "causes": "సంభవించే కారణాలు",
        "management": "తీసుకోవాల్సిన నిర్వహణ చర్యలు",
        "prevention": "నివారణ చర్యలు",
        "productivity": "పంట దిగుబడి సూచనలు",
        "treatment": "చికిత్స సమాచారం",
        "safety": "పురుగుమందులు మరియు చికిత్స భద్రత",
        "safety_warning": "ఈ చిత్రం ఆధారంగా మాత్రమే పురుగుమందు వాడకండి. ముందుగా తెగులు లేదా వ్యాధిని నిర్ధారించుకోండి.",
        "expert": "తెలంగాణకు సంబంధించిన సలహాల కోసం PJTSAU, స్థానిక వ్యవసాయ అధికారి లేదా కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
        "history": "ఇటీవలి విశ్లేషణ చరిత్ర",
        "no_history": "మీరు చిత్రాన్ని విశ్లేషించిన తర్వాత చరిత్ర ఇక్కడ కనిపిస్తుంది.",
        "clear_history": "చరిత్రను తొలగించండి",
        "footer": "PlantPulse AI చిత్రం ఆధారంగా ప్రాథమిక అంచనాలు మరియు సాధారణ పంట సూచనలను అందిస్తుంది. చికిత్స నిర్ణయాల ముందు వ్యవసాయ నిపుణుడితో నిర్ధారించుకోండి.",
        "image_preview": "అప్‌లోడ్ చేసిన పంట చిత్రం",
        "not_available": "ఈ వర్గానికి సంబంధించిన సూచనలు ప్రస్తుతం అందుబాటులో లేవు.",
        "healthy_note": "ఆరోగ్యంగా ఉన్నట్లు అంచనా వచ్చినప్పుడు పురుగుమందు అవసరం లేదు. పంటను క్రమం తప్పకుండా పరిశీలించండి."
    },
    "hi": {
        "welcome": "आपकी धान की फसल के स्वास्थ्य के लिए स्मार्ट सहायक",
        "tagline": "धान की फसल की तस्वीर अपलोड करें और प्रारंभिक AI अनुमान तथा फसल देखभाल संबंधी सुझाव प्राप्त करें।",
        "upload_title": "अपनी धान की फसल की जाँच करें",
        "upload_help": "धान की पत्ती या पौधे की स्पष्ट JPG, JPEG या PNG तस्वीर चुनें।",
        "analysis": "फसल स्वास्थ्य विश्लेषण",
        "prediction": "अनुमानित श्रेणी",
        "confidence": "मॉडल का विश्वास स्कोर",
        "confidence_note": "यह स्कोर मॉडल के अनुमान को दर्शाता है। यह रोग की पुष्टि की गारंटी नहीं है।",
        "uncertain": "मॉडल इस अनुमान को लेकर निश्चित नहीं है। स्पष्ट तस्वीर अपलोड करें और कृषि विशेषज्ञ से पुष्टि करें।",
        "scientific": "वैज्ञानिक नाम",
        "symptoms": "दिखाई देने वाले लक्षण",
        "causes": "संभावित कारण",
        "management": "अनुशंसित प्रबंधन",
        "prevention": "बचाव के उपाय",
        "productivity": "फसल उत्पादकता सुझाव",
        "treatment": "उपचार की जानकारी",
        "safety": "कीटनाशक और उपचार सुरक्षा",
        "safety_warning": "केवल इस तस्वीर के अनुमान के आधार पर कीटनाशक का उपयोग न करें। पहले कीट या रोग की पुष्टि करें।",
        "expert": "तेलंगाना के लिए सलाह हेतु PJTSAU, स्थानीय कृषि अधिकारी या कृषि विज्ञान केंद्र (KVK) से संपर्क करें।",
        "history": "हाल के विश्लेषण का इतिहास",
        "no_history": "तस्वीर का विश्लेषण करने के बाद आपका इतिहास यहाँ दिखाई देगा।",
        "clear_history": "इतिहास हटाएँ",
        "footer": "PlantPulse AI तस्वीरों के आधार पर प्रारंभिक अनुमान और सामान्य फसल मार्गदर्शन देता है। उपचार का निर्णय लेने से पहले कृषि विशेषज्ञ से पुष्टि करें।",
        "image_preview": "अपलोड की गई फसल की तस्वीर",
        "not_available": "इस श्रेणी के लिए मार्गदर्शन अभी उपलब्ध नहीं है।",
        "healthy_note": "स्वस्थ फसल के अनुमान पर कीटनाशक की सलाह नहीं दी जाती। फसल की नियमित निगरानी जारी रखें।"
    }
}


def text(key):
    """Return the selected language's UI text."""
    translated = get_translation(lang, key)
    if translated != key:
        return translated
    return FALLBACK_TEXT.get(lang, FALLBACK_TEXT["en"]).get(
        key, FALLBACK_TEXT["en"].get(key, key)
    )


def translate_guidance(category_key, field, original):
    """Translate a guidance field, retaining English as a safe fallback."""
    try:
        return get_guidance_translation(lang, category_key, field, original)
    except (KeyError, TypeError, AttributeError):
        return original


# ---------------------------------------------------------
# SESSION HISTORY
# ---------------------------------------------------------
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []


# ---------------------------------------------------------
# PROFESSIONAL STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f4faf4 0%, #ffffff 42%);
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #176b3a;
        margin-bottom: 0.15rem;
    }
    .subtitle {
        color: #52665a;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
    }
    .section-heading {
        color: #176b3a;
        font-weight: 750;
        padding-top: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background: #f0f8f1;
        border: 1px solid #d7eadb;
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown('<div class="main-title">🌱 PlantPulse AI</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="subtitle">{text("welcome")}<br>{text("tagline")}</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("## 🌾 PlantPulse AI")
st.sidebar.caption("Rice crop health • AI image analysis • Multilingual guidance")
st.sidebar.markdown("---")
st.sidebar.info(
    "This tool provides a preliminary image-based prediction. "
    "It does not replace field inspection or an agricultural expert."
)


# ---------------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------------
st.markdown(f"### 📷 {text('upload_title')}")
uploaded_file = st.file_uploader(
    text("upload_help"),
    type=["jpg", "jpeg", "png"],
    key="rice_image_upload"
)

if uploaded_file is None:
    st.info("👆 " + text("upload_help"))
else:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("The uploaded file could not be read. Please choose a valid JPG or PNG image.")
    else:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        left, right = st.columns([1, 1.35], gap="large")

        with left:
            st.image(
               image_rgb,
               caption=text("image_preview"),
               width="stretch"
)

        # -------------------------------------------------
        # PREPROCESS AND PREDICT
        # -------------------------------------------------
        resized = cv2.resize(image_rgb, (224, 224))
        processed = resized.astype("float32") / 255.0
        processed = processed * 2.0 - 1.0
        processed = np.expand_dims(processed, axis=0)

        with st.spinner("Analysing your crop image..."):
            predictions = model.predict(processed, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        predicted_label = str(
            label_encoder.inverse_transform([predicted_index])[0]
        )
        confidence = float(predictions[0][predicted_index]) * 100

        guidance_original = crop_guidance.get(predicted_label)
        predicted_display_name = get_guidance_translation(
        lang,
        predicted_label,
        "name",
       guidance_original.get("name", predicted_label) if guidance_original else predicted_label
)

        with right:
            st.markdown(f"### 🌿 {text('analysis')}")
            st.metric(text("prediction"), predicted_display_name)
            st.metric(text("confidence"), f"{confidence:.2f}%")
            st.progress(min(max(confidence / 100, 0.0), 1.0))
            st.caption(text("confidence_note"))

            if confidence < 60:
                        st.warning(f"⚠️ {text('uncertain')}")

        # Avoid adding the same result repeatedly on Streamlit reruns.
        current_signature = (
            uploaded_file.name,
            predicted_label,
            round(confidence, 2)
        )
        if (
            not st.session_state.analysis_history
            or st.session_state.analysis_history[0].get("signature") != current_signature
        ):
            st.session_state.analysis_history.insert(
                0,
                {
                    "signature": current_signature,
                    "time": datetime.now().strftime("%d-%b-%Y %I:%M %p"),
                    "file": uploaded_file.name,
                    "category": predicted_label.replace("_", " "),
                    "confidence": f"{confidence:.2f}%"
                }
            )
            st.session_state.analysis_history = st.session_state.analysis_history[:10]

        st.divider()

        # -------------------------------------------------
        # GUIDANCE
        # -------------------------------------------------
        if guidance_original is None:
            st.warning(text("not_available"))
        else:
            guidance = guidance_original.copy()

            fields_to_translate = [
                "name",
                "type",
                "symptoms",
                "possible_causes",
                "management",
                "prevention",
                "productivity_tips",
                "treatment_info"
            ]

            for field in fields_to_translate:
                if field in guidance:
                    guidance[field] = translate_guidance(
                        predicted_label,
                        field,
                        guidance[field]
                    )

            st.markdown(f"## 🌾 {guidance.get('name', predicted_label)}")
            if guidance.get("scientific_name"):
                st.caption(
                    f"{text('scientific')}: {guidance['scientific_name']}"
                )

            if guidance.get("type"):
                st.caption(guidance["type"])

            # Two-column guidance layout
            col1, col2 = st.columns(2, gap="large")

            with col1:
                with st.container(border=True):
                    st.markdown(f"### 🔎 {text('symptoms')}")
                    for item in guidance.get("symptoms", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 🧪 {text('causes')}")
                    for item in guidance.get("possible_causes", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 🛡️ {text('prevention')}")
                    for item in guidance.get("prevention", []):
                        st.write(f"• {item}")

            with col2:
                with st.container(border=True):
                    st.markdown(f"### 🌱 {text('management')}")
                    for item in guidance.get("management", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 🌾 {text('productivity')}")
                    for item in guidance.get("productivity_tips", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 💊 {text('treatment')}")
                    treatment = guidance.get("treatment_info")
                    if isinstance(treatment, list):
                        for item in treatment:
                            st.write(f"• {item}")
                    elif treatment:
                        st.write(treatment)

            if predicted_label == "Healthy":
                st.success(text("healthy_note"))

        # -------------------------------------------------
        # SAFETY AND EXPERT ADVICE
        # -------------------------------------------------
        st.divider()
        st.markdown(f"### ⚠️ {text('safety')}")
        st.warning(text("safety_warning"))

        # The safety list is kept as supplied in crop_guidance.py.
        # It is displayed in English unless a translated safety
        # list is added to the language dictionary.
        checklist_title = {
         "en": "View detailed safety checklist",
         "te": "వివరమైన భద్రతా తనిఖీ జాబితాను చూడండి",
         "hi": "विस्तृत सुरक्षा जाँच सूची देखें"
         }.get(lang, "View detailed safety checklist")

        with st.expander(checklist_title):
            for item in get_treatment_safety(lang):

                st.write(f"• {item}")

        st.info(text("expert"))

        st.caption(text("footer"))


# ---------------------------------------------------------
# RECENT ANALYSIS HISTORY
# ---------------------------------------------------------
st.divider()
st.markdown(f"## 🕘 {text('history')}")

if not st.session_state.analysis_history:
    st.caption(text("no_history"))
else:
    history_rows = [
        {
            text("date_time"): item["time"],
            text("image"): item["file"],
            text("prediction"): item["category"],
            text("confidence"): item["confidence"]
        }
        for item in st.session_state.analysis_history
    ]

    st.dataframe(
        history_rows,
        width="stretch",
        hide_index=True
    )

    if st.button(text("clean_history"), type="secondary"):
        st.session_state.analysis_history = []
        st.rerun()


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.caption("🌱 PlantPulse AI | Preliminary rice crop image analysis")
import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import joblib
from pathlib import Path
from datetime import datetime

from crop_guidance import crop_guidance, TREATMENT_SAFETY
from language_translations import get_translation, get_guidance_translation, get_treatment_safety


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="PlantPulse AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "rice_mobilenetv2_finetuned.keras"
ENCODER_PATH = PROJECT_DIR / "rice_label_encoder.pkl"


# ---------------------------------------------------------
# LOAD MODEL AND ENCODER
# ---------------------------------------------------------
@st.cache_resource
def load_model_and_encoder():
    loaded_model = tf.keras.models.load_model(MODEL_PATH)
    loaded_encoder = joblib.load(ENCODER_PATH)
    return loaded_model, loaded_encoder


model, label_encoder = load_model_and_encoder()


# ---------------------------------------------------------
# LANGUAGE HELPERS
# ---------------------------------------------------------
language_options = {
    "English": "en",
    "తెలుగు": "te",
    "हिन्दी": "hi"
}

selected_language = st.sidebar.selectbox(
    "🌐 Select language / భాషను ఎంచుకోండి / भाषा चुनें",
    options=list(language_options.keys())
)
lang = language_options[selected_language]


# Fallback text is used only if a key is not present in the
# language_translations.py file.
FALLBACK_TEXT = {
    "en": {
        "welcome": "Smart Rice Crop Health Assistant",
        "tagline": "Upload a rice crop image to receive a preliminary AI prediction and practical crop-care guidance.",
        "upload_title": "Analyse your rice crop",
        "upload_help": "Choose a clear JPG, JPEG or PNG image of a rice leaf or plant.",
        "analysis": "Crop health analysis",
        "prediction": "Predicted category",
        "confidence": "Model confidence",
        "confidence_note": "This score reflects the model's prediction. It is not a guarantee of diagnostic accuracy.",
        "uncertain": "The model is uncertain about this prediction. Try a clearer image and seek confirmation from an agricultural expert.",
        "scientific": "Scientific name",
        "symptoms": "Visible symptoms",
        "causes": "Possible causes",
        "management": "Recommended management",
        "prevention": "Prevention",
        "productivity": "Crop productivity suggestions",
        "treatment": "Treatment information",
        "safety": "Pesticide and treatment safety",
        "safety_warning": "Do not apply a pesticide based only on this image prediction. Confirm the pest or disease first.",
        "expert": "For Telangana-specific advice, consult PJTSAU, your local Agriculture Officer or Krishi Vigyan Kendra (KVK).",
        "history": "Recent analysis history",
        "no_history": "Your analysis history will appear here after you analyse an image.",
        "clear_history": "Clear history",
        "footer": "PlantPulse AI provides preliminary image-based predictions and general crop guidance. Confirm the diagnosis with an agricultural expert before treatment decisions.",
        "image_preview": "Uploaded crop image",
        "not_available": "Guidance for this category is not available yet.",
        "healthy_note": "No pesticide is recommended for a healthy prediction. Continue routine crop monitoring."
    },
    "te": {
        "welcome": "మీ వరి పంట ఆరోగ్యానికి స్మార్ట్ సహాయకుడు",
        "tagline": "వరి పంట చిత్రాన్ని అప్‌లోడ్ చేసి ప్రాథమిక AI అంచనా మరియు పంట సంరక్షణ సూచనలు పొందండి.",
        "upload_title": "మీ వరి పంటను పరిశీలించండి",
        "upload_help": "వరి ఆకు లేదా మొక్కకు సంబంధించిన స్పష్టమైన JPG, JPEG లేదా PNG చిత్రాన్ని ఎంచుకోండి.",
        "analysis": "పంట ఆరోగ్య విశ్లేషణ",
        "prediction": "అంచనా వేసిన వర్గం",
        "confidence": "మోడల్ అంచనా స్థాయి",
        "confidence_note": "ఈ శాతం మోడల్ అంచనాను మాత్రమే సూచిస్తుంది. ఇది వ్యాధి నిర్ధారణకు హామీ కాదు.",
        "uncertain": "ఈ అంచనాపై మోడల్‌కు పూర్తి నమ్మకం లేదు. స్పష్టమైన చిత్రాన్ని అప్‌లోడ్ చేసి వ్యవసాయ నిపుణుడితో నిర్ధారించుకోండి.",
        "scientific": "శాస్త్రీయ పేరు",
        "symptoms": "కనిపించే లక్షణాలు",
        "causes": "సంభవించే కారణాలు",
        "management": "తీసుకోవాల్సిన నిర్వహణ చర్యలు",
        "prevention": "నివారణ చర్యలు",
        "productivity": "పంట దిగుబడి సూచనలు",
        "treatment": "చికిత్స సమాచారం",
        "safety": "పురుగుమందులు మరియు చికిత్స భద్రత",
        "safety_warning": "ఈ చిత్రం ఆధారంగా మాత్రమే పురుగుమందు వాడకండి. ముందుగా తెగులు లేదా వ్యాధిని నిర్ధారించుకోండి.",
        "expert": "తెలంగాణకు సంబంధించిన సలహాల కోసం PJTSAU, స్థానిక వ్యవసాయ అధికారి లేదా కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.",
        "history": "ఇటీవలి విశ్లేషణ చరిత్ర",
        "no_history": "మీరు చిత్రాన్ని విశ్లేషించిన తర్వాత చరిత్ర ఇక్కడ కనిపిస్తుంది.",
        "clear_history": "చరిత్రను తొలగించండి",
        "footer": "PlantPulse AI చిత్రం ఆధారంగా ప్రాథమిక అంచనాలు మరియు సాధారణ పంట సూచనలను అందిస్తుంది. చికిత్స నిర్ణయాల ముందు వ్యవసాయ నిపుణుడితో నిర్ధారించుకోండి.",
        "image_preview": "అప్‌లోడ్ చేసిన పంట చిత్రం",
        "not_available": "ఈ వర్గానికి సంబంధించిన సూచనలు ప్రస్తుతం అందుబాటులో లేవు.",
        "healthy_note": "ఆరోగ్యంగా ఉన్నట్లు అంచనా వచ్చినప్పుడు పురుగుమందు అవసరం లేదు. పంటను క్రమం తప్పకుండా పరిశీలించండి."
    },
    "hi": {
        "welcome": "आपकी धान की फसल के स्वास्थ्य के लिए स्मार्ट सहायक",
        "tagline": "धान की फसल की तस्वीर अपलोड करें और प्रारंभिक AI अनुमान तथा फसल देखभाल संबंधी सुझाव प्राप्त करें।",
        "upload_title": "अपनी धान की फसल की जाँच करें",
        "upload_help": "धान की पत्ती या पौधे की स्पष्ट JPG, JPEG या PNG तस्वीर चुनें।",
        "analysis": "फसल स्वास्थ्य विश्लेषण",
        "prediction": "अनुमानित श्रेणी",
        "confidence": "मॉडल का विश्वास स्कोर",
        "confidence_note": "यह स्कोर मॉडल के अनुमान को दर्शाता है। यह रोग की पुष्टि की गारंटी नहीं है।",
        "uncertain": "मॉडल इस अनुमान को लेकर निश्चित नहीं है। स्पष्ट तस्वीर अपलोड करें और कृषि विशेषज्ञ से पुष्टि करें।",
        "scientific": "वैज्ञानिक नाम",
        "symptoms": "दिखाई देने वाले लक्षण",
        "causes": "संभावित कारण",
        "management": "अनुशंसित प्रबंधन",
        "prevention": "बचाव के उपाय",
        "productivity": "फसल उत्पादकता सुझाव",
        "treatment": "उपचार की जानकारी",
        "safety": "कीटनाशक और उपचार सुरक्षा",
        "safety_warning": "केवल इस तस्वीर के अनुमान के आधार पर कीटनाशक का उपयोग न करें। पहले कीट या रोग की पुष्टि करें।",
        "expert": "तेलंगाना के लिए सलाह हेतु PJTSAU, स्थानीय कृषि अधिकारी या कृषि विज्ञान केंद्र (KVK) से संपर्क करें।",
        "history": "हाल के विश्लेषण का इतिहास",
        "no_history": "तस्वीर का विश्लेषण करने के बाद आपका इतिहास यहाँ दिखाई देगा।",
        "clear_history": "इतिहास हटाएँ",
        "footer": "PlantPulse AI तस्वीरों के आधार पर प्रारंभिक अनुमान और सामान्य फसल मार्गदर्शन देता है। उपचार का निर्णय लेने से पहले कृषि विशेषज्ञ से पुष्टि करें।",
        "image_preview": "अपलोड की गई फसल की तस्वीर",
        "not_available": "इस श्रेणी के लिए मार्गदर्शन अभी उपलब्ध नहीं है।",
        "healthy_note": "स्वस्थ फसल के अनुमान पर कीटनाशक की सलाह नहीं दी जाती। फसल की नियमित निगरानी जारी रखें।"
    }
}


def text(key):
    """Return the selected language's UI text."""
    translated = get_translation(lang, key)
    if translated != key:
        return translated
    return FALLBACK_TEXT.get(lang, FALLBACK_TEXT["en"]).get(
        key, FALLBACK_TEXT["en"].get(key, key)
    )


def translate_guidance(category_key, field, original):
    """Translate a guidance field, retaining English as a safe fallback."""
    try:
        return get_guidance_translation(lang, category_key, field, original)
    except (KeyError, TypeError, AttributeError):
        return original


# ---------------------------------------------------------
# SESSION HISTORY
# ---------------------------------------------------------
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []


# ---------------------------------------------------------
# PROFESSIONAL STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f4faf4 0%, #ffffff 42%);
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #176b3a;
        margin-bottom: 0.15rem;
    }
    .subtitle {
        color: #52665a;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
    }
    .section-heading {
        color: #176b3a;
        font-weight: 750;
        padding-top: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background: #f0f8f1;
        border: 1px solid #d7eadb;
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown('<div class="main-title">🌱 PlantPulse AI</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="subtitle">{text("welcome")}<br>{text("tagline")}</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("## 🌾 PlantPulse AI")
st.sidebar.caption("Rice crop health • AI image analysis • Multilingual guidance")
st.sidebar.markdown("---")
st.sidebar.info(
    "This tool provides a preliminary image-based prediction. "
    "It does not replace field inspection or an agricultural expert."
)


# ---------------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------------
st.markdown(f"### 📷 {text('upload_title')}")
uploaded_file = st.file_uploader(
    text("upload_help"),
    type=["jpg", "jpeg", "png"],
    key="rice_image_upload"
)

if uploaded_file is None:
    st.info("👆 " + text("upload_help"))
else:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("The uploaded file could not be read. Please choose a valid JPG or PNG image.")
    else:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        left, right = st.columns([1, 1.35], gap="large")

        with left:
            st.image(
               image_rgb,
               caption=text("image_preview"),
               width="stretch"
)

        # -------------------------------------------------
        # PREPROCESS AND PREDICT
        # -------------------------------------------------
        resized = cv2.resize(image_rgb, (224, 224))
        processed = resized.astype("float32") / 255.0
        processed = processed * 2.0 - 1.0
        processed = np.expand_dims(processed, axis=0)

        with st.spinner("Analysing your crop image..."):
            predictions = model.predict(processed, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        predicted_label = str(
            label_encoder.inverse_transform([predicted_index])[0]
        )
        confidence = float(predictions[0][predicted_index]) * 100

        guidance_original = crop_guidance.get(predicted_label)

        with right:
            st.markdown(f"### 🌿 {text('analysis')}")
            st.metric(text("prediction"), predicted_label.replace("_", " "))
            st.metric(text("confidence"), f"{confidence:.2f}%")
            st.progress(min(max(confidence / 100, 0.0), 1.0))
            st.caption(text("confidence_note"))

            if confidence < 60:
                        st.warning(f"⚠️ {text('uncertain')}")

        # Avoid adding the same result repeatedly on Streamlit reruns.
        current_signature = (
            uploaded_file.name,
            predicted_label,
            round(confidence, 2)
        )
        if (
            not st.session_state.analysis_history
            or st.session_state.analysis_history[0].get("signature") != current_signature
        ):
            st.session_state.analysis_history.insert(
                0,
                {
                    "signature": current_signature,
                    "time": datetime.now().strftime("%d-%b-%Y %I:%M %p"),
                    "file": uploaded_file.name,
                    "category": predicted_label.replace("_", " "),
                    "confidence": f"{confidence:.2f}%"
                }
            )
            st.session_state.analysis_history = st.session_state.analysis_history[:10]

        st.divider()

        # -------------------------------------------------
        # GUIDANCE
        # -------------------------------------------------
        if guidance_original is None:
            st.warning(text("not_available"))
        else:
            guidance = guidance_original.copy()

            fields_to_translate = [
                "name",
                "type",
                "symptoms",
                "possible_causes",
                "management",
                "prevention",
                "productivity_tips",
                "treatment_info"
            ]

            for field in fields_to_translate:
                if field in guidance:
                    guidance[field] = translate_guidance(
                        predicted_label,
                        field,
                        guidance[field]
                    )

            st.markdown(f"## 🌾 {guidance.get('name', predicted_label)}")
            if guidance.get("scientific_name"):
                st.caption(
                    f"{text('scientific')}: {guidance['scientific_name']}"
                )

            if guidance.get("type"):
                st.caption(guidance["type"])

            # Two-column guidance layout
            col1, col2 = st.columns(2, gap="large")

            with col1:
                with st.container(border=True):
                    st.markdown(f"### 🔎 {text('symptoms')}")
                    for item in guidance.get("symptoms", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 🧪 {text('causes')}")
                    for item in guidance.get("possible_causes", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 🛡️ {text('prevention')}")
                    for item in guidance.get("prevention", []):
                        st.write(f"• {item}")

            with col2:
                with st.container(border=True):
                    st.markdown(f"### 🌱 {text('management')}")
                    for item in guidance.get("management", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 🌾 {text('productivity')}")
                    for item in guidance.get("productivity_tips", []):
                        st.write(f"• {item}")

                with st.container(border=True):
                    st.markdown(f"### 💊 {text('treatment')}")
                    treatment = guidance.get("treatment_info")
                    if isinstance(treatment, list):
                        for item in treatment:
                            st.write(f"• {item}")
                    elif treatment:
                        st.write(treatment)

            if predicted_label == "Healthy":
                st.success(text("healthy_note"))

        # -------------------------------------------------
        # SAFETY AND EXPERT ADVICE
        # -------------------------------------------------
        st.divider()
        st.markdown(f"### ⚠️ {text('safety')}")
        st.warning(text("safety_warning"))

        # The safety list is kept as supplied in crop_guidance.py.
        # It is displayed in English unless a translated safety
        # list is added to the language dictionary.
        checklist_title = {
         "en": "View detailed safety checklist",
         "te": "వివరమైన భద్రతా తనిఖీ జాబితాను చూడండి",
         "hi": "विस्तृत सुरक्षा जाँच सूची देखें"
         }.get(lang, "View detailed safety checklist")

        with st.expander(checklist_title):
            for item in get_treatment_safety(lang):
                st.write(f"• {item}")

        st.info(text("expert"))

        st.caption(text("footer"))


# ---------------------------------------------------------
# RECENT ANALYSIS HISTORY
# ---------------------------------------------------------
st.divider()
st.markdown(f"## 🕘 {text('history')}")

if not st.session_state.analysis_history:
    st.caption(text("no_history"))
else:
    history_rows = [
        {
            text("date_time"): item["time"],
            text("image"): item["file"],
            text("prediction"): item["category"],
            text("confidence"): item["confidence"]
        }
        for item in st.session_state.analysis_history
    ]

    st.dataframe(
        history_rows,
        width="stretch",
        hide_index=True
    )

    if st.button(text("clean_history"), type="secondary"):
        st.session_state.analysis_history = []
        st.rerun()


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.caption("🌱 PlantPulse AI | Preliminary rice crop image analysis")
