import re

GUJARATI_WORDS = {
    "aaje", "hun", "hato", "hati", "hata", "sathe", "vaat", "thai",
    "emne", "kidhu", "ke", "nu", "na", "ni", "haju", "sudhi", "nathi",
    "thayu", "ane", "ghana", "me", "karine", "aapish", "chhe", "che",
    "tame", "ame", "maru", "taru", "kyare", "kem", "shu", "ma", "thi",
    "pan", "jo", "to", "gayelo", "gayo", "aavish", "moklish"
}

HINDI_WORDS = {
    "aaj", "main", "hum", "hai", "hain", "tha", "thi", "the", "ke",
    "saath", "baat", "hui", "unhone", "kaha", "ki", "abhi", "tak",
    "nahi", "hua", "aur", "bahut", "maine", "karke", "dunga", "karunga",
    "aap", "mera", "tera", "kab", "kaise", "kya", "mein", "se", "par",
    "gaya", "gayi", "bol", "raha", "rahi"
}


def detect_main_language(text: str, whisper_lang: str | None = None) -> str:
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "gujarati"
    if re.search(r"[\u0900-\u097F]", text):
        return "hindi"

    words = set(re.findall(r"[a-zA-Z]+", text.lower()))

    if words & GUJARATI_WORDS:
        return "gujarati"
    if words & HINDI_WORDS:
        return "hindi"

    if whisper_lang == "gu":
        return "gujarati"
    if whisper_lang == "hi":
        return "hindi"
    if whisper_lang == "en":
        return "english"

    return "gujarati"
