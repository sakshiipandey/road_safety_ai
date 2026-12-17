"""
ROADGUARD AI 3.0 — Dedicated Multilingual Language Intelligence Service.

Provides:
- Supported Indian & English language registry with native scripts and TTS support flags
- UI localization dictionary & dynamic Sarvam Translate v1/Mayura v1 helper
- Multilingual road-safety advisory text + Bulbul v4 Flash audio synthesis
- Rule + Sarvam 105B complaint language detection & understanding
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from integrations.sarvam_ai import BULBUL_TTS_LANGUAGES, SarvamClient

SUPPORTED_LANGUAGES: Dict[str, Dict[str, Any]] = {
    "hi-IN": {"name": "Hindi", "native_name": "हिन्दी", "tts_supported": True, "sample": "मेरे गाँव की सड़क पर गड्ढे हैं और बारिश में पानी भर जाता है।"},
    "en-IN": {"name": "English (India)", "native_name": "English", "tts_supported": True, "sample": "There are deep potholes near the unlit highway curve."},
    "hinglish": {"name": "Hinglish (Code-Mixed)", "native_name": "Hinglish", "tts_supported": True, "bcp47": "hi-IN", "sample": "Highway par streetlights nahi hain aur bahut potholes hain."},
    "bn-IN": {"name": "Bengali", "native_name": "বাংলা", "tts_supported": True, "sample": "আমাদের এলাকার রাস্তা খুব খারাপ এবং জল জমে থাকে।"},
    "ta-IN": {"name": "Tamil", "native_name": "தமிழ்", "tts_supported": True, "sample": "எங்கள் பகுதி சாலையில் பெரிய பள்ளங்கள் உள்ளன."},
    "te-IN": {"name": "Telugu", "native_name": "తెలుగు", "tts_supported": True, "sample": "మా ప్రాంతంలోని రహదారిపై లోతైన గుంతలు ఉన్నాయి."},
    "mr-IN": {"name": "Marathi", "native_name": "मराठी", "tts_supported": True, "sample": "आमच्या भागातील रस्त्यावर मोठे खड्डे पडले आहेत."},
    "gu-IN": {"name": "Gujarati", "native_name": "ગુજરાતી", "tts_supported": True, "sample": "અમારા વિસ્તારના રસ્તા પર મોટા ખાડા છે."},
    "kn-IN": {"name": "Kannada", "native_name": "ಕನ್ನಡ", "tts_supported": True, "sample": "ನಮ್ಮ ಪ್ರದೇಶದ ರಸ್ತೆಯಲ್ಲಿ ದೊಡ್ಡ ಗುಂಡಿಗಳಿವೆ."},
    "ml-IN": {"name": "Malayalam", "native_name": "മലയാളം", "tts_supported": True, "sample": "ഞങ്ങളുടെ പ്രദേശത്തെ റോഡിൽ വലിയ കുഴികൾ ഉണ്ട്."},
    "pa-IN": {"name": "Punjabi", "native_name": "ਪੰਜਾਬੀ", "tts_supported": True, "sample": "ਸਾਡੇ ਇਲਾਕੇ ਦੀ ਸੜਕ ਤੇ ਡੂੰਘੇ ਟੋਏ ਹਨ।"},
    "od-IN": {"name": "Odia", "native_name": "ଓଡ଼ିଆ", "tts_supported": True, "sample": "ଆମ ଅଞ୍ଚଳର ରାସ୍ତାରେ ବଡ଼ ବଡ଼ ଖାଲ ଅଛି।"},
    "as-IN": {"name": "Assamese", "native_name": "অসমীয়া", "tts_supported": False, "sample": "আমাৰ অঞ্চলৰ ৰাস্তাত বহুতো গাঁত আছে।"},
    "ur-IN": {"name": "Urdu", "native_name": "اردو", "tts_supported": False, "sample": "ہمارے علاقے کی سڑک پر گہرے گڑھے ہیں۔"},
}

UI_STRINGS: Dict[str, Dict[str, str]] = {
    "en-IN": {
        "hero_title": "ROADGUARD AI 3.0 — India's Multilingual Road Safety Ecosystem",
        "hero_sub": "Predict. Explain. Speak. Route. Prioritize. Prevent.",
        "bhashasetu_title": "BhashaSetu — Speak Your Road Problem",
        "bhashasetu_sub": "Report unsafe roads, potholes, missing streetlights, or waterlogging in your own language.",
        "submit_btn": "Register Road Safety Complaint",
        "gps_consent": "I consent to sharing approximate/GPS location for road inspection routing.",
        "ephemeral_note": "Voice Privacy: Spoken audio is transcribed in-memory and never stored on disk (0s retention).",
    },
    "hi-IN": {
        "hero_title": "ROADGUARD AI 3.0 — भारत का बहुभाषी सड़क सुरक्षा एआई तंत्र",
        "hero_sub": "अनुमान लगाएं. समझाएं. बोलें. सुरक्षित मार्ग चुनें. प्राथमिकता तय करें. रोकथाम करें.",
        "bhashasetu_title": "भाषासेतु — अपनी सड़क की समस्या बोलकर बताएं",
        "bhashasetu_sub": "गड्ढे, टूटी सड़क, अंधेरा मोड़ या जलभराव की शिकायत अपनी भाषा में दर्ज करें।",
        "submit_btn": "सड़क सुरक्षा शिकायत दर्ज करें",
        "gps_consent": "मैं सड़क निरीक्षण के लिए अपनी लोकेशन (GPS) साझा करने की सहमति देता/देती हूँ।",
        "ephemeral_note": "आवाज़ गोपनीयता: आपकी आवाज़ केवल मेमोरी में प्रोसेस होती है और सर्वर पर सेव नहीं की जाती (0s संग्रहण)।",
    },
    "bn-IN": {
        "hero_title": "ROADGUARD AI 3.0 — ভারতের বহুভাষিক সড়ক নিরাপত্তা এআই ব্যবস্থা",
        "hero_sub": "পূর্বাভাস. ব্যাখ্যা. কণ্ঠস্বর. নিরাপদ পথ. অগ্রাধিকার. প্রতিরোধ.",
        "bhashasetu_title": "ভাষাসেতু — আপনার রাস্তার সমস্যা বলুন",
        "bhashasetu_sub": "রাস্তার গর্ত, ভাঙা রাস্তা, আলোর অভাব বা জল জমার অভিযোগ নিজের ভাষায় জানান।",
        "submit_btn": "সড়ক নিরাপত্তা অভিযোগ নথিভুক্ত করুন",
        "gps_consent": "রাস্তা পরিদর্শনের জন্য লোকেশন (GPS) শেয়ার করতে আমি সম্মতি দিচ্ছি।",
        "ephemeral_note": "ভয়েস গোপনীয়তা: অডিও শুধুমাত্র মেমরিতে প্রসেস হয় এবং সংরক্ষণ করা হয় না।",
    },
    "ta-IN": {
        "hero_title": "ROADGUARD AI 3.0 — இந்தியாவின் பன்மொழி சாலை பாதுகாப்பு AI தளம்",
        "hero_sub": "கணிக்கவும். விளக்கவும். பேசவும். பாதுகாப்பான வழி. முன்னுரிமை. தடுப்பு.",
        "bhashasetu_title": "பாஷாசேது — உங்கள் சாலை பிரச்சனையை பேசுங்கள்",
        "bhashasetu_sub": "குழிகள், தெருவிளக்கு இல்லாதது, நீர் தேக்கம் போன்ற புகார்களை உங்கள் மொழியில் பதிவு செய்யுங்கள்.",
        "submit_btn": "சாலை பாதுகாப்பு புகாரை பதிவு செய்",
        "gps_consent": "சாலை ஆய்விற்காக இருப்பிட (GPS) தகவலை பகிர சம்மதிக்கிறேன்.",
        "ephemeral_note": "குரல் தனியுரிமை: குரல் பதிவு சேமிக்கப்படுவதில்லை (0s தக்கவைப்பு).",
    },
    "te-IN": {
        "hero_title": "ROADGUARD AI 3.0 — భారతదేశ బహుభాషా రహదారి భద్రతా AI వ్యవస్థ",
        "hero_sub": "అంచనా. వివరణ. వాయిస్. సురక్షిత మార్గం. ప్రాధాన్యత. నివారణ.",
        "bhashasetu_title": "భాషాసేతు — మీ రహదారి సమస్యను చెప్పండి",
        "bhashasetu_sub": "గుంతలు, వీధి దీపాలు లేకపోవడం లేదా నీరు నిలవడం గురించి మీ భాషలో ఫిర్యాదు చేయండి.",
        "submit_btn": "రహదారి భద్రతా ఫిర్యాదు నమోదు చేయండి",
        "gps_consent": "రహదారి తనిఖీ కోసం లొకేషన్ (GPS) పంచుకోవడానికి నేను అంగీకరిస్తున్నాను.",
        "ephemeral_note": "వాయిస్ గోప్యత: ఆడియో మెమరీలో మాత్రమే ప్రాసెస్ చేయబడుతుంది మరియు సేవ్ చేయబడదు.",
    },
    "mr-IN": {
        "hero_title": "ROADGUARD AI 3.0 — भारताची बहुभाषिक रस्ता सुरक्षा एआय प्रणाली",
        "hero_sub": "अंदाज. स्पष्टीकरण. आवाज. सुरक्षित मार्ग. प्राधान्य. प्रतिबंध.",
        "bhashasetu_title": "भाषासेतू — तुमच्या रस्त्याची समस्या बोला",
        "bhashasetu_sub": "खड्डे, खराब रस्ता, पथदिव्यांचा अभाव किंवा पाणी साचण्याची तक्रार तुमच्या भाषेत नोंदवा.",
        "submit_btn": "रस्ता सुरक्षा तक्रार नोंदवा",
        "gps_consent": "रस्ता तपासणीसाठी लोकेशन (GPS) शेअर करण्यास माझी संमती आहे.",
        "ephemeral_note": "आवाज गोपनीयता: ऑडिओ सेव्ह केला जात नाही (0s स्टोरेज).",
    },
    "kn-IN": {
        "hero_title": "ROADGUARD AI 3.0 — ಭಾರತದ ಬಹುಭಾಷಾ ರಸ್ತೆ ಸುರಕ್ಷತಾ AI ವ್ಯವಸ್ಥೆ",
        "hero_sub": "ಮುನ್ಸೂಚನೆ. ವಿವರಣೆ. ಧ್ವನಿ. ಸುರಕ್ಷಿತ ಮಾರ್ಗ. ಆದ್ಯತೆ. ತಡೆಗಟ್ಟುವಿಕೆ.",
        "bhashasetu_title": "ಭಾಷಾಸೇತು — ನಿಮ್ಮ ರಸ್ತೆ ಸಮಸ್ಯೆಯನ್ನು ಹೇಳಿ",
        "bhashasetu_sub": "ಗುಂಡಿಗಳು, ಬೀದಿದೀಪಗಳ ಕೊರತೆ ಅಥವಾ ನೀರು ನಿಲ್ಲುವ ದೂರನ್ನು ನಿಮ್ಮ ಭಾಷೆಯಲ್ಲಿ ಸಲ್ಲಿಸಿ.",
        "submit_btn": "ರಸ್ತೆ ಸುರಕ್ಷತಾ ದೂರು ದಾಖಲಿಸಿ",
        "gps_consent": "ರಸ್ತೆ ಪರಿಶೀಲನೆಗಾಗಿ ಸ್ಥಳ (GPS) ಹಂಚಿಕೊಳ್ಳಲು ನಾನು ಸಮ್ಮತಿಸುತ್ತೇನೆ.",
        "ephemeral_note": "ಧ್ವನಿ ಗೌಪ್ಯತೆ: ಆಡಿಯೋವನ್ನು ಡಿಸ್ಕ್‌ನಲ್ಲಿ ಉಳಿಸಲಾಗುವುದಿಲ್ಲ (0s ಸಂಗ್ರಹಣೆ).",
    },
}


COMPLAINT_CATEGORIES: List[str] = [
    "Potholes",
    "Road cracks",
    "Damaged road surface",
    "Waterlogging",
    "Missing streetlights",
    "Damaged traffic signs",
    "Broken barriers",
    "Road obstructions",
    "Dangerous junctions",
    "Other road infrastructure issues",
]

# Multilingual keyword signals for offline & hybrid complaint classification
MULTILINGUAL_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Potholes": ["pothole", "potholes", "गड्ढ", "गड्ढे", "khadda", "khadde", "gaddhe", "গর্ত", "குழி", "గుంత", "खड्ड", "ಗುಂಡಿ", "കുഴി", "ਟੋਏ", "ଖାଲ"],
    "Waterlogging": ["waterlog", "flood", "water", "rain", "पानी", "जलभराव", "जम", "paani", "জল", "நீர்", "నీరు", "पाणी", "ನೀರು", "വെള്ളം"],
    "Missing streetlights": ["streetlight", "light", "dark", "lamp", "अंधेरा", "लाइट", "रोशनी", "बिजली", "streeetlight", "আলো", "விளக்கு", "దీప", "दिवे", "ದೀಪ"],
    "Damaged traffic signs": ["sign", "signboard", "chevron", "board", "संकेत", "बोर्ड", "সাइन", "பலகை", "బోర్డు", "फलक"],
    "Broken barriers": ["barrier", "guardrail", "railing", "divider", "बैरियर", "रेल", "रेलिंग"],
    "Road obstructions": ["obstruct", "tree", "boulder", "landslide", "debris", "block", "पेड़", "पत्थर", "मलबा", "रुकावट"],
    "Dangerous junctions": ["junction", "crossing", "intersection", "chowk", "चौराहा", "मोड़", "turn", "hairpin", "curve"],
    "Road cracks": ["crack", "cracks", "दरार", "फट", "ফাটল", "விரிசல்"],
    "Damaged road surface": ["damaged", "broken road", "रस्ता खराब", "सड़क टूटी", "खराब", "रस्ता", "রাস্তা খারাপ", "கெட்ட சாலை", "चेर"],
}


def detect_script_language(text: str) -> str:
    """Detect primary Indic script or Hinglish/English heuristically when offline."""
    if not text:
        return "en-IN"
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            return "hi-IN"
        if 0x0980 <= cp <= 0x09FF:
            return "bn-IN"
        if 0x0B80 <= cp <= 0x0BFF:
            return "ta-IN"
        if 0x0C00 <= cp <= 0x0C7F:
            return "te-IN"
        if 0x0A80 <= cp <= 0x0AFF:
            return "gu-IN"
        if 0x0C80 <= cp <= 0x0CFF:
            return "kn-IN"
        if 0x0D00 <= cp <= 0x0D7F:
            return "ml-IN"
        if 0x0A00 <= cp <= 0x0A7F:
            return "pa-IN"
        if 0x0B00 <= cp <= 0x0B7F:
            return "od-IN"

    lower = text.lower()
    hinglish_markers = ("nahi", "hain", "hai", "sadak", "gaddhe", "paani", "par", "mein", "bahut", "kharab", "mod", "raasta")
    if any(re.search(rf"\b{m}\b", lower) for m in hinglish_markers):
        return "hinglish"
    return "en-IN"


def get_ui_text(lang_code: str) -> Dict[str, str]:
    """Return UI strings for selected language, falling back cleanly to English."""
    if lang_code == "hinglish":
        return UI_STRINGS["en-IN"]
    return UI_STRINGS.get(lang_code, UI_STRINGS["en-IN"])


class MultilingualService:
    """Coordinates Sarvam AI STT, Translate, TTS, and 105B with resilient fallbacks."""

    def __init__(self, client: Optional[SarvamClient] = None) -> None:
        self.client = client or SarvamClient()

    def resolve_tts_language(self, lang_code: str) -> str:
        meta = SUPPORTED_LANGUAGES.get(lang_code, {})
        bcp = meta.get("bcp47", lang_code)
        return bcp

    def transcribe_citizen_audio(
        self,
        audio_bytes: bytes,
        filename: str = "citizen_voice.wav",
        lang_code: str = "auto",
        mode: str = "transcribe",
    ) -> Dict[str, Any]:
        resolved = self.resolve_tts_language(lang_code) if lang_code != "auto" else None
        return self.client.speech_to_text(
            audio_bytes=audio_bytes,
            filename=filename,
            mode=mode,
            language_code=resolved,
            prompt="Indian road safety infrastructure complaint: potholes, streetlights, waterlogging, highways, curves.",
        )

    def translate_preserving_terms(
        self,
        text: str,
        source_lang: str,
        target_lang: str = "en-IN",
    ) -> Dict[str, Any]:
        src = "hi-IN" if source_lang == "hinglish" else source_lang
        tgt = "hi-IN" if target_lang == "hinglish" else target_lang
        colloquial = source_lang == "hinglish" or target_lang == "hinglish"
        return self.client.translate_text(
            text=text,
            source_language_code=src,
            target_language_code=tgt,
            colloquial=colloquial,
        )

    def understand_complaint(
        self,
        text: str,
        language_hint: str = "auto",
    ) -> Dict[str, Any]:
        """
        Use Sarvam 105B (when configured) + deterministic multilingual keyword fallback
        to extract structured road complaint entities, category, severity, and missing info.
        """
        detected_lang = (
            detect_script_language(text)
            if language_hint in ("auto", "", None)
            else language_hint
        )

        # Deterministic baseline extraction
        lower = text.lower()
        matched_cats: List[str] = []
        for cat, kws in MULTILINGUAL_CATEGORY_KEYWORDS.items():
            if any(kw in lower for kw in kws):
                matched_cats.append(cat)

        primary_category = matched_cats[0] if matched_cats else "Other road infrastructure issues"
        severity = "High" if len(matched_cats) >= 2 or any(w in lower for w in ("danger", "fatal", "deep", "बहुत", "गहर", "खतरनाक", "blind", "waterlog", "पानी")) else "Medium"

        # Translate to English for authority dashboard consistency
        english_text = text
        if detected_lang != "en-IN":
            tr_res = self.translate_preserving_terms(text, detected_lang, "en-IN")
            english_text = tr_res.get("translated_text") or text

        road_refs = re.findall(r"\b(?:NH|SH|MDR|VR|RG)-[A-Z0-9-]+\b", text, flags=re.IGNORECASE)
        llm_mode = "deterministic_multilingual_nlp"

        # Upgrade via Sarvam 105B if configured
        if self.client.is_configured:
            sys_prompt = (
                "You are a road safety complaint parser for Indian roads. Extract JSON strictly with keys: "
                "category (one of: " + ", ".join(COMPLAINT_CATEGORIES) + "), "
                "severity (Low, Medium, High), location_hint (string or null), "
                "english_summary (string), missing_fields (list of strings from ['location', 'road_name', 'photo']). "
                "Do not invent facts not in the user's message."
            )
            chat_res = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": text},
                ],
                temperature=0.05,
                max_tokens=300,
            )
            if chat_res.get("available") and chat_res.get("content"):
                try:
                    raw = chat_res["content"]
                    json_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                    if json_match:
                        parsed = json.loads(json_match.group(0))
                        if parsed.get("category") in COMPLAINT_CATEGORIES:
                            primary_category = parsed["category"]
                        if parsed.get("severity") in ("Low", "Medium", "High"):
                            severity = parsed["severity"]
                        if parsed.get("english_summary"):
                            english_text = str(parsed["english_summary"])
                        if parsed.get("location_hint") and not road_refs:
                            road_refs = [str(parsed["location_hint"])]
                        llm_mode = "sarvam_105b_structured"
                except Exception:
                    pass

        missing_info: List[str] = []
        if not road_refs:
            missing_info.append("Precise road/landmark name or GPS location")
        missing_info.append("Optional road photograph for CV triage")

        return {
            "detected_language": detected_lang,
            "original_text": text,
            "english_summary": english_text,
            "primary_category": primary_category,
            "all_detected_categories": matched_cats or [primary_category],
            "estimated_severity": severity,
            "extracted_road_references": road_refs,
            "missing_information_prompts": missing_info,
            "extraction_mode": llm_mode,
        }

    def synthesize_voice_response(
        self,
        text: str,
        lang_code: str = "hi-IN",
        speaker: str = "shubh",
    ) -> Dict[str, Any]:
        """Generate Bulbul v4 Flash audio in user's language, or text fallback if unsupported."""
        tts_lang = self.resolve_tts_language(lang_code)
        if tts_lang not in BULBUL_TTS_LANGUAGES:
            tr = self.translate_preserving_terms(text, "en-IN", lang_code)
            return {
                "available": False,
                "tts_supported": False,
                "provider_mode": "text_only_fallback",
                "target_language_code": lang_code,
                "audio_base64": None,
                "text": tr.get("translated_text", text),
                "message": f"Voice synthesis unavailable for {lang_code}; translated text provided.",
            }

        localized_text = text
        if tts_lang != "en-IN" and detect_script_language(text) == "en-IN":
            tr = self.translate_preserving_terms(text, "en-IN", tts_lang)
            localized_text = tr.get("translated_text", text)

        return self.client.text_to_speech(
            text=localized_text,
            target_language_code=tts_lang,
            speaker=speaker,
        )
