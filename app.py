"""Streamlit app: WHO anemia stage from a CBC report without Hb, MCH, MCHC or HCT.
Needs model_bundle.joblib (made by Section 24 of CBC_Anemia_Thesis_Final.ipynb) in the same folder.
Research prototype, not a medical diagnosis."""
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
SET_A = ['RBC_10e6_uL', 'MCV_fL', 'RDW_CV_pct', 'WBC_per_cumm', 'PLT_per_cumm', 'Age_Years', 'Sex_Female']
EXTRA = ['Neut_pct', 'Lymph_pct', 'Mono_pct', 'Eos_pct', 'MPV_fL', 'ESR_mm_hr']
STAGE_BN = {'Normal': 'স্বাভাবিক', 'Mild': 'মৃদু', 'Moderate': 'মাঝারি', 'Severe': 'তীব্র'}


# ---------- same functions as the notebook (Sections 4.1 and 4.3) ----------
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


@st.cache_resource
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


# ---------- page ----------
st.set_page_config(page_title='Anemia stage without Hb', page_icon='🩸', layout='centered')
st.title('Anemia stage from a CBC report — without Hb')
st.caption('রক্তের CBC রিপোর্ট থেকে Hb ছাড়াই anemia-র WHO stage অনুমান · Research prototype — not a medical diagnosis.')

if not os.path.exists(os.path.join(HERE, 'model_bundle.joblib')):
    st.error('model_bundle.joblib not found. Run Section 24 of the notebook and put the file next to app.py.'); st.stop()
B = load_bundle(); CLASSES = B['classes']; K_FLAG = B.get('k_flag', 2.5)

with st.form('cbc'):
    st.subheader('Required')
    c1, c2 = st.columns(2)
    sex = c1.selectbox('Sex', ['Female', 'Male']); age = c2.number_input('Age (years)', 18, 110, 30)
    rbc = c1.number_input('RBC (million/µL)', 0.5, 9.0, 3.9, 0.01); mcv = c2.number_input('MCV (fL)', 40.0, 140.0, 80.0, 0.1)
    rdw = c1.number_input('RDW-CV (%)', 8.0, 40.0, 16.5, 0.1); wbc = c2.number_input('WBC (/cumm)', 500, 100000, 8000, 100)
    plt_ = c1.number_input('Platelets (/cumm)', 5000, 1500000, 320000, 1000)
    st.subheader('Optional (leave 0 if not on the report)')
    c3, c4 = st.columns(2)
    neut = c3.number_input('Neutrophils %', 0.0, 100.0, 0.0); lymph = c4.number_input('Lymphocytes %', 0.0, 100.0, 0.0)
    mono = c3.number_input('Monocytes %', 0.0, 100.0, 0.0); eos = c4.number_input('Eosinophils %', 0.0, 100.0, 0.0)
    mpv = c3.number_input('MPV (fL)', 0.0, 20.0, 0.0); esr = c4.number_input('ESR (mm/hr)', 0.0, 200.0, 0.0)
    printed = st.number_input('Printed Hb on the report, g/dL (optional — only for the consistency check)', 0.0, 25.0, 0.0, 0.1)
    go = st.form_submit_button('Predict', type='primary')

if go:
    v = lambda x: np.nan if x <= 0 else float(x)
    row = {'RBC_10e6_uL': float(rbc), 'MCV_fL': float(mcv), 'RDW_CV_pct': float(rdw), 'WBC_per_cumm': float(wbc), 'PLT_per_cumm': float(plt_),
           'Age_Years': float(age), 'Sex_Female': int(sex == 'Female'), 'Neut_pct': v(neut), 'Lymph_pct': v(lymph),
           'Mono_pct': v(mono), 'Eos_pct': v(eos), 'MPV_fL': v(mpv), 'ESR_mm_hr': v(esr)}
    r = predict(B, row)
    if r['confident']:
        name = CLASSES[r['stage']]; st.success(f"### WHO stage: **{name}** ({STAGE_BN.get(name, '')})")
        st.caption('One stage: the model is confident.')
    else:
        a, b = CLASSES[r['pair'][0]], CLASSES[r['pair'][1]]
        st.warning(f"### WHO stage: **{a} or {b}** ({STAGE_BN.get(a, '')} অথবা {STAGE_BN.get(b, '')})")
        st.caption('Two adjacent stages: the model is not sure; the true stage is most likely one of these.')
    m1, m2, m3 = st.columns(3)
    m1.metric('Estimated Hb', f"{r['hb']:.1f} g/dL", help=f"Typical error ± {r['sigma']:.1f} g/dL")
    m2.metric('Anemia', 'YES' if r['anemia'] else 'NO', f"{r['anemia_p']:.0%} probability", delta_color='off')
    m3.metric('Inputs used', 'Set C (13)' if r['mode'] == 'C' else 'Set A (7)')
    st.bar_chart(pd.Series(r['prob'], index=CLASSES, name='Probability'))
    with st.expander('Hb estimate of each model'):
        st.table(pd.Series(r['member_hb'], name='Hb (g/dL)').round(2))
    if printed > 0:
        z = (printed - r['hb']) / r['sigma']
        msg = f"Printed {printed:.1f} vs estimated {r['hb']:.1f} g/dL (z = {z:+.1f})"
        (st.error(msg + ' — printed Hb does not fit the rest of the report; please re-check.') if abs(z) > K_FLAG else st.info(msg + ' — consistent.'))
    with st.spinner('Explaining…'):
        top = shap_top(B, r)
    st.subheader('Why? (SHAP, top 5 inputs)')
    st.table(pd.DataFrame(top, columns=['Input', 'Effect on estimated Hb (g/dL)']).set_index('Input').round(2))
    st.caption('Positive = pushes the estimated Hb up (less anemia). SHAP explains the model, not the cause of anemia.')

st.divider()
st.caption('Leakage-controlled ML for WHO anemia severity from CBC without Hb, Hb-derived indices and HCT · '
           'Daffodil International University, Dept. of CSE · Supervisor: Md Masum Billah. '
           'Hb, MCH, MCHC, HCT and RDW-SD are never used. Not for clinical use.')
