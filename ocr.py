"""Read a photo of a CBC report with Tesseract and pull out the values the form needs.
Hb is read only for the printed-Hb check; it is never a model input. MCH, MCHC, HCT/PCV and RDW-SD are skipped."""
import re

# form key -> label pattern; checked in this order, first match on a line wins
LABELS = [
    ('printed', r'\b(ha?emoglobin|hgb|hb)\b'),
    ('rbc', r'\b(r\.?\s?b\.?\s?c|red\s+(blood\s+)?cell)'),
    ('mcv', r'\bmcv\b'),
    ('rdw', r'\brdw\b'),
    ('wbc', r'\b(w\.?\s?b\.?\s?c|total\s+(leu[ck]ocyte|w\.?b\.?c|count)|t\.?\s?c\b)'),
    ('plt_', r'\b(platelet|plt)'),
    ('neut', r'neutro'), ('lymph', r'lympho'), ('mono', r'\bmono'), ('eos', r'eosino'),
    ('mpv', r'\bmpv\b'), ('esr', r'\besr\b'),
]
SKIP = r'\b(mchc?|hct|pcv|ha?ematocrit|rdw[\s\-_]*sd)\b'  # Hb-derived or not used
NUM = r'(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)'


def _first_number(text):
    m = re.search(NUM, text)
    return float(m.group(1).replace(',', '')) if m else None


def _scale(key, v):
    # reports print WBC as 7500 or 7.5 (x10^9/L), platelets as 250000, 250 (x10^3) or 2.5 (lakh)
    if key == 'wbc' and v < 200: return v * 1000
    if key == 'plt_':
        if v < 20: return v * 100000
        if v < 2000: return v * 1000
    return v


def parse(text):
    """Text of one report -> {form key: value}. Only keys that were found."""
    out = {}
    for line in text.splitlines():
        low = line.lower()
        if not out.get('age'):
            m = re.search(r'\bage\s*[:\-]?\s*(\d{1,3})', low)
            if m: out['age'] = int(m.group(1))
        if 'sex' not in out:
            m = re.search(r'\b(female|male)\b', low) or re.search(r'\bsex\s*[:\-/]?\s*([fm])\b', low)
            if m: out['sex'] = 'Female' if m.group(1).startswith('f') else 'Male'
        if re.search(SKIP, low): continue
        for key, pat in LABELS:
            m = re.search(pat, low)
            if m and key not in out:
                v = _first_number(low[m.end():])
                if v is not None: out[key] = _scale(key, v)
                break
    return out


def read_image(file):
    """Uploaded image -> (text, values). Needs the tesseract program (packages.txt on Streamlit Cloud)."""
    import pytesseract
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(file)).convert('L')
    if img.width < 1600: img = img.resize((img.width * 2, img.height * 2))
    text = pytesseract.image_to_string(img, config='--psm 6')
    return text, parse(text)


if __name__ == '__main__':  # self-check on a typed report
    sample = """Patient: X   Age : 35 Years   Sex : Female
    Haemoglobin (Hb)      14.7 g/dL   12.0 - 15.5
    Total RBC count        3.50 x10^6/uL
    HCT / PCV              28.7 %
    MCV                    82.0 fL
    MCH                    27.1 pg
    MCHC                   33.0 g/dL
    RDW-CV                 14.5 %
    RDW-SD                 45.1 fL
    Total WBC count        7.0 x10^9/L
    Neutrophils            62 %
    Lymphocytes            30 %
    Monocytes              05 %
    Eosinophils            03 %
    Platelet count         2,60,000 /cumm
    MPV                    10.0 fL
    ESR (Westergren)       35 mm/1st hr"""
    got = parse(sample)
    want = dict(age=35, sex='Female', printed=14.7, rbc=3.5, mcv=82.0, rdw=14.5, wbc=7000.0,
                neut=62.0, lymph=30.0, mono=5.0, eos=3.0, plt_=260000.0, mpv=10.0, esr=35.0)
    assert got == want, (got, want)
    print('ocr parse self-check ok')
