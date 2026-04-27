import re, unicodedata
from spellchecker import SpellChecker
spell = SpellChecker(language="en")

def normalize_whitespace(txt: str) -> str:
    txt = txt.replace("\r\n", "\n")
    txt = re.sub(r"\n{3,}", "\n\n", txt)          # collapse big gaps
    txt = re.sub(r"(?<!\n)\n(?!\n)", " ", txt)   # line‑break → space inside paragraphs
    txt = re.sub(r"\s+([.,@\-()])", r"\1", txt)   # strip spaces before punctuation
    txt = re.sub(r"([.,@\-()])\s+", r"\1", txt)   # strip spaces after punctuation
    return txt.strip()

def fix_ocr_artifacts(txt: str) -> str:
    # 1️⃣ Remove the “Claire”/“Clair” noise that appears in the middle of words
    txt = re.sub(r"\b[Cc]lair[e]?n?e?s?\b", "", txt)

    # 2️⃣ Collapse three‑or‑more repeated letters (e.g., “HiGHuiicutTs” → “HIGHCUTS”)
    txt = re.sub(r"(.)\1{2,}", r"\1\1", txt)

    # 3️⃣ Normalise ligatures (ﬁ → fi, ﬂ → fl)
    txt = unicodedata.normalize("NFKC", txt)

    # 4️⃣ Replace en‑dash/em‑dash with a hyphen
    txt = txt.replace("–", "-").replace("—", "-")
    return txt

def spell_correct(txt: str) -> str:
    words = txt.split()
    corrected = []
    for w in words:
        # Skip obvious non‑words (dates, emails, all‑caps acronyms)
        if re.fullmatch(r"\d{2,4}[-/]\d{2,4}[-/]\d{2,4}", w) or "@" in w or w.isupper():
            corrected.append(w)
            continue
        if w.lower() not in spell:
            corrected.append(spell.correction(w) or w)
        else:
            corrected.append(w)
    return " ".join(corrected)

def clean_text(raw: str) -> str:
    txt = normalize_whitespace(raw)
    txt = fix_ocr_artifacts(txt)
    txt = spell_correct(txt)
    txt = re.sub(r" {2,}", " ", txt)   # final collapse of double spaces
    return txt.strip()

def fast_clean_text(raw_text: str) -> str:
    """
    A highly optimized cleaning function for live API endpoints.
    Strips out heavy spell-checking but fixes whitespace, ligatures, and major OCR noise.
    Executes in milliseconds.
    """
    if not raw_text:
        return ""

    # 1. Normalize unicode (fixes weird PDF ligatures like 'ﬁ' -> 'fi')
    text = unicodedata.normalize("NFKC", raw_text)

    # 2. Normalize whitespace (Fast Regex)
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)          # Collapse massive gaps
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)    # Fix shattered lines within paragraphs
    
    # 3. Strip spaces around punctuation
    text = re.sub(r"\s+([.,@\-()])", r"\1", text)
    text = re.sub(r"([.,@\-()])\s+", r"\1", text)
    
    # 4. Remove common OCR noise (Optional, but regex is usually fast enough)
    text = re.sub(r"\b[Cc]lair[e]?n?e?s?\b", "", text) # The specific Kaggle noise
    text = text.replace("–", "-").replace("—", "-")

    # 5. Final collapse of double spaces
    text = re.sub(r" {2,}", " ", text)
    
    return text.strip()