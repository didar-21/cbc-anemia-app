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
    ('neut', r'neutro'), ('lymph', r'l?ymph'), ('mono', r'\bmono'), ('eos', r'eosino'),
    ('mpv', r'\bmpv\b'), ('esr', r'\besr\b|m+/\s*[1i]st\s*h'),
]
SKIP = r'\b(mchc?|hct|pcv|ha?ematocrit|rdw[\s\-_]*sd|analy[sz]er|automated|estimation|curve|histogram)\b'
# a number: Indian/Western grouping (2,60,000 / 193,000), comma decimal (15,5), or plain
NUM = re.compile(r'\d{1,3}(?:,\d{2})*,\d{3}(?!\d)|\d+,\d(?!\d)|\d+(?:\.\d+)?')
RANGE_NEXT = re.compile(r'^\s*[-–~]\s*\d')
# plausible value on a report; outside it we try a dropped decimal point, then give up (missed beats wrong)
PLAUSIBLE = {'printed': (3, 22), 'rbc': (1.5, 8), 'mcv': (50, 130), 'rdw': (9, 30), 'wbc': (1000, 60000),
             'plt_': (10000, 1200000), 'neut': (1, 99), 'lymph': (1, 99), 'mono': (0, 30), 'eos': (0, 40),
             'mpv': (5, 15), 'esr': (0, 150)}


def _scale(key, v):
    # reports print WBC as 7500 or 7.5 (x10^9/L), platelets as 250000, 250 (x10^3) or 2.5 (lakh)
    if key == 'wbc' and v < 200: return v * 1000
    if key == 'plt_':
        if v < 20: return v * 100000
        if v < 2000: return v * 1000
    return v


def _plausible(key, v):
    lo, hi = PLAUSIBLE[key]
    for x in (v, v / 10, v / 100):  # OCR often drops the decimal point: 518 -> 5.18, 174 -> 17.4
        if lo <= x <= hi: return round(x, 2)
        if key in ('wbc', 'plt_', 'neut', 'lymph', 'mono', 'eos', 'esr'): break  # whole numbers, no decimal to lose
    return None


def _value(key, rest):
    """First number after the label that is not part of a reference range and is plausible."""
    for m in NUM.finditer(rest):
        s = m.group(0)
        if RANGE_NEXT.match(rest[m.end():]) or re.search(r'[-–]\s*$', rest[:m.start()]): continue
        v = float(s.replace(',', '.')) if re.fullmatch(r'\d+,\d', s) else float(s.replace(',', ''))
        v = _plausible(key, _scale(key, v))
        if v is not None: return v
    return None


def parse(text):
    """Text of one report -> {form key: value}. Only keys that were found."""
    out = {}
    for line in text.splitlines():
        low = line.lower()
        if 'age' not in out:
            m = re.search(r'\bage\s*[:\-.]?\s*(\d{1,3})', low)
            if m and 18 <= int(m.group(1)) <= 100: out['age'] = int(m.group(1))
        if 'sex' not in out:
            m = re.search(r'\b(female|male)\b', low) or re.search(r'\bsex\s*[:\-/]?\s*([fm])\b', low)
            if m: out['sex'] = 'Female' if m.group(1).startswith('f') else 'Male'
        if re.search(SKIP, low): continue
        for key, pat in LABELS:
            m = re.search(pat, low)
            if m:
                if key not in out:
                    unit_only = key == 'esr' and not m.group(0).startswith('esr')  # 'mm/1st hr': value sits before the unit
                    v = _value(key, low[max(0, m.start() - 10):m.start()] if unit_only else low[m.end():])
                    if v is not None: out[key] = v
                break
    return out


def read_image(file):
    """Uploaded image -> (text, values). Two Tesseract layouts, merged. Needs tesseract (packages.txt on Streamlit Cloud)."""
    import pytesseract
    from PIL import Image, ImageOps
    img = ImageOps.autocontrast(ImageOps.exif_transpose(Image.open(file)).convert('L'))
    if img.width < 2400: img = img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
    texts = [pytesseract.image_to_string(img, config=f'--psm {p}') for p in (6, 4)]
    found = parse(texts[0])
    for k, v in parse(texts[1]).items(): found.setdefault(k, v)
    return texts[0], found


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
    # traps seen on real reports: comma decimal, lost decimal point, analyser line, reference ranges, junk values
    tricky = """Patient's Name * X Age: 20 Yrs. Sex: Male
    (Estimations carried out by Automated WBC 5-Diff Analyzer)
    Hemoglobin (Hb) 15,5 g/dl Child:10-13 g/dl
    Fotal WBC Count (TC) 5,300 /cumm _Adult-4000- 11000/cumm
    ymphocytes 36 % Child: 52 - 62 %
    Eosinophils 83
    'Total RBC Count 518 = mil M: 4.56.5
    Total Platelet Count(PC) 150,000 - 450,000/cumm
    aencate grer 28 mm/1st hr. M:0-10"""
    got = parse(tricky)
    want = dict(age=20, sex='Male', printed=15.5, wbc=5300.0, lymph=36.0, rbc=5.18, esr=28.0)
    assert got == want, (got, want)
    print('ocr tricky self-check ok')
