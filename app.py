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
STAGE_COLOR = {'Normal': '#5E8A6A', 'Mild': '#CFA54A', 'Moderate': '#C4743F', 'Severe': '#8E2430'}
ACCENT, MUTED, UP = '#8E2430', '#C9C3BC', '#5E8A6A'
EXAMPLES = {  # the three test reports from the thesis check
    'Microcytic, female': dict(sex='Female', age=28, rbc=3.9, mcv=76.0, rdw=17.5, wbc=9000, plt_=380000),
    'Full report, male': dict(sex='Male', age=45, rbc=4.1, mcv=88.0, rdw=15.8, wbc=7500, plt_=250000,
                              neut=62.0, lymph=30.0, mono=5.0, eos=3.0, mpv=10.0, esr=35.0),
    'Printed Hb check': dict(sex='Female', age=35, rbc=3.5, mcv=82.0, rdw=14.5, wbc=7000, plt_=260000, printed=14.7),
}
DEFAULTS = dict(sex='Female', age=30, rbc=3.9, mcv=80.0, rdw=16.5, wbc=8000, plt_=320000,
                neut=0.0, lymph=0.0, mono=0.0, eos=0.0, mpv=0.0, esr=0.0, printed=0.0)

st.set_page_config(page_title='Anemia stage without Hb', page_icon=':material/bloodtype:', layout='centered')
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap');
.block-container{padding-top:32px;max-width:820px}
h1{font-weight:500 !important;letter-spacing:-.01em}
.mono{font-family:'IBM Plex Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums}
.note{display:flex;gap:12px;align-items:baseline;padding:12px 16px;border-radius:10px;background:#F1EFEC;margin:8px 0 16px;font-size:.92rem}
.note .d{flex:none;width:8px;height:8px;border-radius:4px;transform:translateY(-1px)}
.note.flag{background:#F6ECEC;box-shadow:inset 3px 0 0 #8E2430}
.card{border-radius:12px;padding:20px 24px;margin:8px 0 16px;background:#fff;border:1px solid rgba(31,29,27,.08);box-shadow:inset 4px 0 0 #8E2430}
.card .k{margin:0;font-size:.85rem;color:#6B645E}.card h2{margin:4px 0;padding:0;font-size:2rem;font-weight:500;color:#1F1D1B}
.card .s{margin:0;color:#6B645E;font-size:.9rem}
.stat{display:flex;align-items:baseline;gap:24px;flex-wrap:wrap;margin:4px 0 8px}
.stat .hb{font-size:2.4rem;font-weight:500}.stat .m{color:#6B645E;font-size:.9rem}
.scale{position:relative;height:12px;border-radius:6px;margin:36px 0 28px}
.scale .band{position:absolute;top:-4px;height:20px;border-radius:6px;background:rgba(31,29,27,.16)}
.scale .dot{position:absolute;top:-8px;width:4px;height:28px;background:#1F1D1B;border-radius:2px}
.scale .lab{position:absolute;top:-32px;font-size:.8rem;font-weight:500;transform:translateX(-50%);white-space:nowrap}
.scale .tick{position:absolute;top:16px;font-size:.72rem;color:#6B645E;transform:translateX(-50%)}
.row{display:flex;align-items:center;gap:12px;margin:8px 0;font-size:.9rem}
.row .n{width:152px;flex:none}.row .t{flex:1;background:#ECE9E5;border-radius:4px;height:8px;position:relative}
.row .f{height:8px;border-radius:4px}.row .v{width:60px;text-align:right}
.mid{position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:#A39B94}
</style>""", unsafe_allow_html=True)
def note(text, color='#A39B94', kind=''):
    st.markdown(f'<div class="note {kind}"><span class="d" style="background:{color}"></span><span>{text}</span></div>', unsafe_allow_html=True)

st.title('Anemia stage from a CBC report, without Hb')
st.caption('রক্তের CBC রিপোর্ট থেকে Hb ছাড়াই anemia-র WHO stage অনুমান')
note('<b>Research prototype, not a medical diagnosis.</b> Talk to a doctor about any real report', ACCENT)

if not os.path.exists(os.path.join(HERE, 'model_bundle.joblib')):
    st.error('model_bundle.joblib not found. Run Section 24 of the notebook and put the file next to app.py.'); st.stop()
B = load_bundle(); CLASSES = B['classes']; K_FLAG = B.get('k_flag', 2.5)

for k, v in DEFAULTS.items(): st.session_state.setdefault(k, v)
def load_example(ex):
    for k, v in {**DEFAULTS, **ex}.items(): st.session_state[k] = v
st.write('Try an example')
ec = st.columns(len(EXAMPLES) + 1)
for col, (name, ex) in zip(ec, EXAMPLES.items()): col.button(name, on_click=load_example, args=(ex,), use_container_width=True)
ec[-1].button('Clear', on_click=load_example, args=({},), use_container_width=True)

with st.form('cbc'):
    st.markdown('##### 1 · Patient and basic CBC')
    c1, c2 = st.columns(2)
    c1.selectbox('Sex', ['Female', 'Male'], key='sex'); c2.number_input('Age (years)', 18, 110, key='age')
    c1.number_input('RBC (million/µL)', 0.5, 9.0, step=0.01, key='rbc', help='Typical adult: 3.8–5.8')
    c2.number_input('MCV (fL)', 40.0, 140.0, step=0.1, key='mcv', help='Typical adult: 80–100')
    c1.number_input('RDW-CV (%)', 8.0, 40.0, step=0.1, key='rdw', help='Typical adult: 11.5–14.5')
    c2.number_input('WBC (/cumm)', 500, 100000, step=100, key='wbc', help='Typical adult: 4,000–11,000')
    c1.number_input('Platelets (/cumm)', 5000, 1500000, step=1000, key='plt_', help='Typical adult: 150,000–450,000')
    with st.expander('2 · Optional: differential count, MPV, ESR (uses the 13-input model)'):
        st.caption('Leave 0 if a value is not on the report')
        c3, c4 = st.columns(2)
        c3.number_input('Neutrophils %', 0.0, 100.0, key='neut'); c4.number_input('Lymphocytes %', 0.0, 100.0, key='lymph')
        c3.number_input('Monocytes %', 0.0, 100.0, key='mono'); c4.number_input('Eosinophils %', 0.0, 100.0, key='eos')
        c3.number_input('MPV (fL)', 0.0, 20.0, key='mpv'); c4.number_input('ESR (mm/hr)', 0.0, 200.0, key='esr')
    with st.expander('3 · Optional: check the printed Hb'):
        st.number_input('Printed Hb on the report, g/dL (only for the consistency check, never used by the model)',
                        0.0, 25.0, step=0.1, key='printed')
    go = st.form_submit_button('Predict', type='primary', use_container_width=True)


def bars(items, scale, signed=False, lead=None):
    # items: (name, value); scale: value that fills the whole bar (or half, when signed)
    out = []
    for n, v in items:
        w = min(abs(v) / scale, 1) * (50 if signed else 100)
        left = (50 if v >= 0 else 50 - w) if signed else 0
        col = (UP if v >= 0 else ACCENT) if signed else (ACCENT if n == lead else MUTED)
        val = f'{v:+.2f}' if signed else f'{v:.0%}'
        out.append(f'<div class="row"><span class="n">{n}</span><span class="t">{"<span class=mid></span>" if signed else ""}'
                   f'<span class="f" style="position:absolute;left:{left}%;width:{w}%;background:{col}"></span></span>'
                   f'<span class="v mono">{val}</span></div>')
    st.markdown(''.join(out), unsafe_allow_html=True)


def hb_scale(hb, s, female):
    lo, hi = 4.0, 18.0; pos = lambda x: (min(max(x, lo), hi) - lo) / (hi - lo) * 100
    cut = 12.0 if female else 13.0
    segs = [(lo, 8, 'Severe'), (8, 11, 'Moderate'), (11, cut, 'Mild'), (cut, hi, 'Normal')]
    grad = ','.join(f'{STAGE_COLOR[n]} {pos(a)}%,{STAGE_COLOR[n]} {pos(b)}%' for a, b, n in segs)
    ticks = ''.join(f'<span class="tick mono" style="left:{pos(x)}%">{x:g}</span>' for x in (8, 11, cut))
    st.markdown(f'<div class="scale" style="background:linear-gradient(90deg,{grad})">'
                f'<span class="band" style="left:{pos(hb - s)}%;width:{pos(hb + s) - pos(hb - s)}%"></span>'
                f'<span class="dot" style="left:calc({pos(hb)}% - 2px)"></span>'
                f'<span class="lab mono" style="left:{pos(hb)}%">{hb:.1f} g/dL</span>{ticks}</div>', unsafe_allow_html=True)
    st.caption(f"WHO cut-offs for {'non-pregnant women' if female else 'men'} (g/dL). "
               f"Grey band = typical error ±{s:.1f} g/dL")


if go:
    ss = st.session_state; v = lambda x: np.nan if x <= 0 else float(x)
    row = {'RBC_10e6_uL': float(ss.rbc), 'MCV_fL': float(ss.mcv), 'RDW_CV_pct': float(ss.rdw), 'WBC_per_cumm': float(ss.wbc),
           'PLT_per_cumm': float(ss.plt_), 'Age_Years': float(ss.age), 'Sex_Female': int(ss.sex == 'Female'),
           'Neut_pct': v(ss.neut), 'Lymph_pct': v(ss.lymph), 'Mono_pct': v(ss.mono), 'Eos_pct': v(ss.eos),
           'MPV_fL': v(ss.mpv), 'ESR_mm_hr': v(ss.esr)}
    diff = [ss.neut, ss.lymph, ss.mono, ss.eos]
    if all(x > 0 for x in diff) and not 85 <= sum(diff) <= 105:
        note(f'The differential count adds up to <span class="mono">{sum(diff):.0f}%</span>. Please check for a typing error', '#CFA54A')
    r = predict(B, row); female = row['Sex_Female'] == 1

    if r['confident']:
        name = CLASSES[r['stage']]; head, sub = f'{name} · {STAGE_BN.get(name, "")}', 'One stage: the model is confident'
    else:
        a, name = CLASSES[r['pair'][0]], CLASSES[r['pair'][1]]
        head = f'{a} or {name} · {STAGE_BN.get(a, "")} অথবা {STAGE_BN.get(name, "")}'
        sub = 'Two adjacent stages: the model is not sure, the true stage is most likely one of these'
    st.markdown(f'<div class="card"><p class="k">WHO anemia stage</p><h2>{head}</h2><p class="s">{sub}</p></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="stat"><span class="hb mono">{r["hb"]:.1f} g/dL</span>'
                f'<span class="m">Estimated Hb, typical error <span class="mono">±{r["sigma"]:.1f}</span></span></div>'
                f'<div class="stat"><span class="m">Anemia <b>{"yes" if r["anemia"] else "no"}</b> · '
                f'<span class="mono">{r["anemia_p"]:.0%}</span> probability</span>'
                f'<span class="m">{"13 inputs (set C)" if r["mode"] == "C" else "7 inputs (set A)"}</span></div>',
                unsafe_allow_html=True)
    hb_scale(r['hb'], r['sigma'], female)

    if ss.printed > 0:
        z = (ss.printed - r['hb']) / r['sigma']
        msg = f'Printed Hb <span class="mono">{ss.printed:.1f}</span> vs estimated <span class="mono">{r["hb"]:.1f} g/dL</span> (<span class="mono">z = {z:+.1f}</span>)'
        if abs(z) > K_FLAG: note(f'<b>Flag:</b> {msg}. The printed Hb does not fit the rest of the report, please re-check it', ACCENT, 'flag')
        else: note(f'{msg}, consistent with the rest of the report', UP)

    t1, t2, t3 = st.tabs(['Stage probabilities', 'Why this result?', 'Each model'])
    with t1:
        bars(list(zip(CLASSES, r['prob'])), 1.0, lead=CLASSES[int(np.argmax(r['prob']))])
    with t2:
        with st.spinner('Explaining…'):
            top = shap_top(B, r)
        bars(top, max(abs(x) for _, x in top) or 1, signed=True)
        st.caption('SHAP, top 5 inputs, in g/dL of estimated Hb. Green pushes Hb up (less anemia), red pushes it down. '
                   'SHAP explains the model, not the cause of anemia')
    with t3:
        st.dataframe(pd.Series(r['member_hb'], name='Hb (g/dL)').round(2), use_container_width=True)
        st.caption('The final estimate is the mean of these four models')

with st.expander('About this model'):
    st.markdown(
        '- **Data:** 1,185 OCR-digitised CBC reports from Bangladeshi laboratories.\n'
        '- **Model:** mean of Ridge, SVR, XGBoost and a Gaussian process, which estimates Hb and maps it to the WHO stage.\n'
        '- **Cross-validated results:** stage accuracy 84.3% (macro-F1 0.825); anemia yes/no accuracy 92.5% '
        '(sensitivity 0.949, specificity 0.883, AUC 0.977); Hb error 0.375 g/dL on average; 81.3% on a laboratory '
        'the model never saw.\n'
        '- **Never used as input:** Hb, MCH, MCHC, HCT and RDW-SD.\n'
        '- **Limits:** adults (18+) only; pregnancy is not handled; values outside the training range are less reliable.')

st.divider()
st.caption('Thesis project · Daffodil International University, Dept. of CSE · Supervisor: Md Masum Billah  \n'
           'Research prototype, not a medical diagnosis. Hb, MCH, MCHC, HCT and RDW-SD are never used as input')
