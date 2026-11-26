"""Model code for the app: WHO anemia stage from a CBC report without Hb, MCH, MCHC, HCT or RDW-SD.
Same functions as CBC_Anemia_Thesis_Final.ipynb (Sections 4.1, 4.3, 24). No Streamlit here."""
import os
import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
SET_A = ['RBC_10e6_uL', 'MCV_fL', 'RDW_CV_pct', 'WBC_per_cumm', 'PLT_per_cumm', 'Age_Years', 'Sex_Female']
EXTRA = ['Neut_pct', 'Lymph_pct', 'Mono_pct', 'Eos_pct', 'MPV_fL', 'ESR_mm_hr']
STAGE_BN = {'Normal': 'স্বাভাবিক', 'Mild': 'মৃদু', 'Moderate': 'মাঝারি', 'Severe': 'তীব্র'}


def engineer(d, mode):
    d = d.copy(); F = d['Sex_Female'].astype(float)
    lRBC = np.log(d['RBC_10e6_uL'].astype(float).clip(lower=1e-3))
    X = d[SET_A].astype(float).copy()
    X['lRBC'] = lRBC; X['lRBC_F'] = lRBC * F; X['lRBC2'] = lRBC ** 2
    X['lRDW'] = np.log(X.RDW_CV_pct.clip(lower=1e-3)); X['lRDW_F'] = X.lRDW * F; X['lRBC_lRDW'] = lRBC * X.lRDW
    X['RDW_per_RBC'] = X.RDW_CV_pct / X.RBC_10e6_uL
    X['lPLT'] = np.log(X.PLT_per_cumm.clip(lower=1)); X['lWBC'] = np.log(X.WBC_per_cumm.clip(lower=1))
    X['PLT_per_RBC'] = X.PLT_per_cumm / X.RBC_10e6_uL / 1e5; X['Age_F'] = X.Age_Years * F
    if mode == 'C':
        for c in EXTRA: X[c] = d[c].astype(float)
        X['lESR'] = np.log1p(X.ESR_mm_hr.clip(lower=0)); X['NLR'] = X.Neut_pct / X.Lymph_pct.clip(lower=1)
    return X

def stage_from_hb(h, female, off):
    cut = np.where(np.asarray(female) == 1, 12.0 + off[2], 13.0 + off[3])
    return np.where(h < 8 + off[0], 3, np.where(h < 11 + off[1], 2, np.where(h < cut, 1, 0)))

def proba_from_hb(h, female, off, s):
    cut = np.where(np.asarray(female) == 1, 12.0 + off[2], 13.0 + off[3])
    c8, c11, cc = norm.cdf((8 + off[0] - h) / s), norm.cdf((11 + off[1] - h) / s), norm.cdf((cut - h) / s)
    return np.clip(np.c_[1 - cc, cc - c11, c11 - c8, c8], 0, 1)


def load_bundle():
    return joblib.load(os.path.join(HERE, 'model_bundle.joblib'))

def member_hb(M, d, mode):
    X = engineer(d, mode); return {n: m.predict(X) for n, m in M['members'].items()}

def predict(B, row):
    mode = 'C' if any(not np.isnan(row[c]) for c in EXTRA) else 'A'
    M = B['models'][mode]; dec = M['dec']; d = pd.DataFrame([row])
    mh = member_hb(M, d, mode); h = np.mean(list(mh.values()), axis=0)
    off, s = np.asarray(dec['offsets']), float(dec['sigma']); fem = d['Sex_Female'].values
    p = proba_from_hb(h, fem, off, s)[0]; k = int(stage_from_hb(h, fem, off)[0])
    bo = dec['bin_offsets']; bcut = 12.0 + bo[0] if fem[0] == 1 else 13.0 + bo[1]
    pair = int(np.argmax(p[:3] + p[1:]))
    return dict(mode=mode, M=M, d=d, member_hb={B['nice'][n]: float(v[0]) for n, v in mh.items()}, hb=float(h[0]), sigma=s,
                prob=p, stage=k, confident=bool(p.max() >= dec['threshold']), pair=(pair, pair + 1),
                anemia=bool(h[0] < bcut), anemia_p=float(norm.cdf((bcut - h[0]) / s)))

def shap_top(B, r, n_perm=40, seed=42):
    # permutation Shapley values against the training medians (no patient rows are stored in the app)
    M, mode = r['M'], r['mode']; cols = M['cols']
    x = r['d'][cols].astype(float).values[0]; base = np.array([M['medians'][c] for c in cols])
    x = np.where(np.isnan(x), base, x); rng = np.random.default_rng(seed); rows, perms = [], []
    for _ in range(n_perm // 2):
        q = rng.permutation(len(cols)); perms += [q, q[::-1]]
    for q in perms:
        cur = base.copy(); rows.append(cur.copy())
        for j in q: cur[j] = x[j]; rows.append(cur.copy())
    A = pd.DataFrame(np.array(rows), columns=cols)
    v = np.mean(list(member_hb(M, A, mode).values()), axis=0).reshape(len(perms), len(cols) + 1)
    phi = np.zeros(len(cols))
    for i, q in enumerate(perms): phi[q] += np.diff(v[i])
    phi /= len(perms)
    return [(B['nice_in'].get(cols[j], cols[j]), float(phi[j])) for j in np.argsort(-np.abs(phi))[:5]]


# ---------- guard: the thesis rule ----------
FORBIDDEN = ('hb', 'hgb', 'haemoglobin', 'hemoglobin', 'mch', 'mchc', 'hct', 'pcv', 'rdw_sd', 'rdw-sd')

def check_no_hb_inputs(B):
    # every model column must come from the allowed CBC inputs (set A + extras + engineered terms of them)
    for mode, M in B['models'].items():
        bad = [c for c in M['cols'] if any(c.lower() == f or c.lower().startswith(f + '_') for f in FORBIDDEN)]
        assert not bad, f'model {mode} uses forbidden inputs: {bad}'


# ---------- batch (one row per report) ----------
# CSV column -> (model key, lowest, highest, required). The same limits as the form.
BATCH_COLS = {
    'Sex': ('Sex_Female', None, None, True), 'Age': ('Age_Years', 18, 110, True),
    'RBC': ('RBC_10e6_uL', 0.5, 9.0, True), 'MCV': ('MCV_fL', 40, 140, True), 'RDW_CV': ('RDW_CV_pct', 8, 40, True),
    'WBC': ('WBC_per_cumm', 500, 100000, True), 'PLT': ('PLT_per_cumm', 5000, 1500000, True),
    'Neut': ('Neut_pct', 0, 100, False), 'Lymph': ('Lymph_pct', 0, 100, False), 'Mono': ('Mono_pct', 0, 100, False),
    'Eos': ('Eos_pct', 0, 100, False), 'MPV': ('MPV_fL', 0, 20, False), 'ESR': ('ESR_mm_hr', 0, 200, False),
    'Printed_Hb': (None, 0, 25, False),
}

def template_csv():
    return ('ID,' + ','.join(BATCH_COLS) + '\n'
            'R1,F,28,3.9,76,17.5,9000,380000,,,,,,,\n'
            'R2,M,45,4.1,88,15.8,7500,250000,62,30,5,3,10,35,\n'
            'R3,F,35,3.5,82,14.5,7000,260000,,,,,,,14.7\n')

def batch_rows(df):
    """Check every row. Returns (list of (row_label, model_row, printed_hb)), list of error strings)."""
    df = df.rename(columns=lambda c: str(c).strip())
    missing = [c for c, v in BATCH_COLS.items() if v[3] and c not in df.columns]
    if missing: return [], [f'missing columns: {", ".join(missing)}']
    ok, errors = [], []
    for i, rec in df.iterrows():
        label = str(rec['ID']) if 'ID' in df.columns and pd.notna(rec.get('ID')) else f'row {i + 2}'
        row, printed, bad = {}, np.nan, []
        for c, (key, lo, hi, req) in BATCH_COLS.items():
            v = rec.get(c, np.nan)
            if c == 'Sex':
                s = str(v).strip().lower()
                if s in ('f', 'female', 'mohila', 'নারী', 'মহিলা'): row[key] = 1
                elif s in ('m', 'male', 'purush', 'পুরুষ'): row[key] = 0
                else: bad.append('Sex (use F or M)')
                continue
            v = pd.to_numeric(v, errors='coerce')
            if pd.isna(v) or (not req and v <= 0):
                if req: bad.append(f'{c} empty')
                v = np.nan
            elif not lo <= v <= hi: bad.append(f'{c}={v:g} outside {lo:g}-{hi:g}')
            if key is None: printed = v
            else: row[key] = float(v)
        if bad: errors.append(f'{label}: ' + '; '.join(bad))
        else: ok.append((label, row, printed))
    return ok, errors
