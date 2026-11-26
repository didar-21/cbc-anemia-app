"""Streamlit app: WHO anemia stage from a CBC report without Hb, MCH, MCHC, HCT or RDW-SD.
Needs model_bundle.joblib (made by Section 24 of CBC_Anemia_Thesis_Final.ipynb) in the same folder.
Research prototype, not a medical diagnosis."""
import io
import os
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

import core
import i18n
import ocr
import report

STAGE_COLOR = {'Normal': '#5E8A6A', 'Mild': '#CFA54A', 'Moderate': '#C4743F', 'Severe': '#8E2430'}
ACCENT, MUTED, UP = '#8E2430', '#C9C3BC', '#5E8A6A'
EXAMPLES = {  # normal reference + the three test reports from the thesis check
    'ex_n': dict(sex='Female', age=30, rbc=4.6, mcv=88.0, rdw=13.0, wbc=7000, plt_=260000),
    'ex_a': dict(sex='Female', age=28, rbc=3.9, mcv=76.0, rdw=17.5, wbc=9000, plt_=380000),
    'ex_c': dict(sex='Male', age=45, rbc=4.1, mcv=88.0, rdw=15.8, wbc=7500, plt_=250000,
                 neut=62.0, lymph=30.0, mono=5.0, eos=3.0, mpv=10.0, esr=35.0),
    'ex_flag': dict(sex='Female', age=35, rbc=3.5, mcv=82.0, rdw=14.5, wbc=7000, plt_=260000, printed=14.7),
}
DEFAULTS = dict(sex='Female', age=30, rbc=3.9, mcv=80.0, rdw=16.5, wbc=8000, plt_=320000,
                neut=0.0, lymph=0.0, mono=0.0, eos=0.0, mpv=0.0, esr=0.0, printed=0.0)
# form key -> (label, lowest, highest, step, typical adult range or None)
FIELDS = {
    'rbc': ('RBC (million/µL)', 0.5, 9.0, 0.01, '3.8–5.8'), 'mcv': ('MCV (fL)', 40.0, 140.0, 0.1, '80–100'),
    'rdw': ('RDW-CV (%)', 8.0, 40.0, 0.1, '11.5–14.5'), 'wbc': ('WBC (/cumm)', 500, 100000, 100, '4,000–11,000'),
    'plt_': ('Platelets (/cumm)', 5000, 1500000, 1000, '150,000–450,000'),
    'neut': ('Neutrophils %', 0.0, 100.0, 1.0, None), 'lymph': ('Lymphocytes %', 0.0, 100.0, 1.0, None),
    'mono': ('Monocytes %', 0.0, 100.0, 1.0, None), 'eos': ('Eosinophils %', 0.0, 100.0, 1.0, None),
    'mpv': ('MPV (fL)', 0.0, 20.0, 0.1, None), 'esr': ('ESR (mm/hr)', 0.0, 200.0, 1.0, None),
}
REQUIRED = ['sex', 'age', 'rbc', 'mcv', 'rdw', 'wbc', 'plt_']

st.set_page_config(page_title='HemaLens · anemia stage without Hb', page_icon=':material/bloodtype:', layout='wide')
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap');
.block-container{padding-top:32px;max-width:1200px}
h1{font-weight:500 !important;letter-spacing:-.01em;font-size:2.2rem !important}
.mono{font-family:'IBM Plex Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums}
.note{display:flex;gap:12px;align-items:baseline;padding:12px 16px;border-radius:10px;background:#F1EFEC;margin:8px 0 16px;font-size:.92rem}
.note .d{flex:none;width:8px;height:8px;border-radius:4px;transform:translateY(-1px)}
.note.flag{background:#F6ECEC;box-shadow:inset 3px 0 0 #8E2430}
.card{border-radius:12px;padding:20px 24px;margin:0 0 16px;background:#fff;border:1px solid rgba(31,29,27,.08);box-shadow:inset 4px 0 0 #8E2430}
.card .k{margin:0;font-size:.85rem;color:#6B645E}.card h2{margin:4px 0;padding:0;font-size:2rem;font-weight:500;color:#1F1D1B}
.card .s{margin:0;color:#6B645E;font-size:.9rem}
.empty{border:1px solid rgba(31,29,27,.08);background:#fff;border-radius:12px;padding:40px 32px;color:#6B645E}
.empty p{margin:24px 0 12px;color:#1F1D1B}.empty ol{list-style:none;padding:0;margin:0}
.empty li{display:flex;gap:12px;margin:8px 0;font-size:.92rem}
.empty li .mono{flex:none;width:24px;height:24px;border-radius:12px;background:#F1EFEC;color:#8E2430;text-align:center;line-height:24px;font-size:.8rem}
.ghost{position:relative;height:12px;border-radius:6px;background:linear-gradient(90deg,#8E2430 0 28%,#C4743F 28% 50%,#CFA54A 50% 57%,#5E8A6A 57%);opacity:.35}
.ghost span{position:absolute;left:44%;top:-8px;width:4px;height:28px;border-radius:2px;background:#1F1D1B;opacity:.6}
.hero{display:flex;flex-wrap:wrap;gap:8px 24px;margin:4px 0 8px;font-size:.88rem;color:#6B645E}
.hero b{color:#8E2430;font-weight:500;font-size:1rem;margin-right:4px}
.mix{display:flex;height:16px;border-radius:8px;overflow:hidden;gap:2px;margin:8px 0}
.leg{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:.88rem;color:#6B645E;margin-bottom:24px}
.leg i{display:inline-block;width:8px;height:8px;border-radius:4px;margin-right:8px}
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
.brand{display:flex;align-items:center;gap:8px;font-size:1.5rem;font-weight:500;color:#F4F1EC;margin:0 0 4px}
.sbcard{border:1px solid rgba(244,241,236,.1);border-radius:10px;padding:12px 16px;margin:8px 0;background:rgba(244,241,236,.03)}
.sbcard p{margin:0}.sbcard .k{font-size:.75rem;color:#A8A099}.sbcard .v{font-size:.95rem;font-weight:500;color:#F4F1EC;margin:2px 0}
.sbcard .s{font-size:.78rem;color:#A8A099}
.sbcard .k.gap{margin-top:12px}
[data-testid=stSidebarHeader]{height:16px;min-height:16px;padding:8px 16px 0}
[data-testid=stSidebarUserContent]{padding-top:24px}
h5{font-weight:500 !important}
.kpi{font-size:1.8rem;font-weight:500}.kpi-l{color:#6B645E;font-size:.85rem;margin-bottom:24px}
@media (max-width:640px){h1{font-size:1.6rem !important}.stat .hb{font-size:2rem}.row .n{width:112px}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    B = core.load_bundle(); core.check_no_hb_inputs(B); return B


def note(text, color='#A39B94', kind=''):
    st.markdown(f'<div class="note {kind}"><span class="d" style="background:{color}"></span><span>{text}</span></div>',
                unsafe_allow_html=True)


# ---------- state ----------
for k, v in DEFAULTS.items(): st.session_state.setdefault(k, v)
st.session_state.setdefault('lang', 'English')


def set_form(values, ex=None):
    st.session_state['ex_sel'] = ex
    for k, v in {**DEFAULTS, **values}.items(): st.session_state[k] = v
    st.session_state.pop('last', None)


def form_row(ss):
    """Form values -> model row. The printed Hb is deliberately not part of it."""
    v = lambda x: np.nan if x <= 0 else float(x)
    row = {'RBC_10e6_uL': float(ss.rbc), 'MCV_fL': float(ss.mcv), 'RDW_CV_pct': float(ss.rdw),
           'WBC_per_cumm': float(ss.wbc), 'PLT_per_cumm': float(ss.plt_), 'Age_Years': float(ss.age),
           'Sex_Female': int(ss.sex == 'Female'), 'Neut_pct': v(ss.neut), 'Lymph_pct': v(ss.lymph),
           'Mono_pct': v(ss.mono), 'Eos_pct': v(ss.eos), 'MPV_fL': v(ss.mpv), 'ESR_mm_hr': v(ss.esr)}
    return row


def submit():
    ss = st.session_state
    ss['last'] = dict(row=form_row(ss), printed=float(ss.printed),
                      diff=[ss.neut, ss.lymph, ss.mono, ss.eos])


def fill_from_photo():
    ss = st.session_state; f = ss.get('photo')
    ss.pop('photo_result', None)
    if f is None: return
    try:
        text, found = ocr.read_image(f)
    except Exception as e:  # tesseract missing, unreadable image
        ss['photo_result'] = dict(error=str(e)); return
    clipped = {}
    for k, v in found.items():
        if k in FIELDS:
            _, lo, hi, _, _ = FIELDS[k]
            if lo <= v <= hi: clipped[k] = type(DEFAULTS[k])(v)
        elif k == 'age' and 18 <= v <= 110: clipped[k] = int(v)
        elif k == 'printed' and 0 < v <= 25: clipped[k] = float(v)
        elif k == 'sex': clipped[k] = v
    set_form(clipped)
    missing = [k for k in REQUIRED if k not in clipped]
    ss['photo_result'] = dict(text=text, found=clipped, missing=missing)


# ---------- header ----------
B = load_bundle(); CLASSES = B['classes']; K_FLAG = B.get('k_flag', 2.5)
DROP = ('<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true"><path fill="#C2414F" '
        'd="M12 2.5c3.6 4.6 6.5 8.4 6.5 11.7A6.5 6.5 0 0 1 5.5 14.2C5.5 10.9 8.4 7.1 12 2.5z"/></svg>')
PAGES = ['one', 'batch', 'photo', 'about']
st.session_state.setdefault('page', 'one')
with st.sidebar:
    st.markdown(f'<div class="brand">{DROP}<span>HemaLens</span></div>', unsafe_allow_html=True)
    st.segmented_control('Language', ['English', 'বাংলা'], key='lang', label_visibility='collapsed')
LANG = 'bn' if st.session_state.lang == 'বাংলা' else 'en'
L = lambda key, **kw: i18n.t(key, LANG, **kw)
with st.sidebar:
    st.radio(L('nav'), PAGES, key='page', format_func=lambda p: L(f'nav_{p}'))
    cards = [(L('c_model'), L('c_model_v'), L('c_model_s')), (L('c_data'), L('c_data_v'), L('c_data_s'))]
    people = (f'<div class="sbcard"><p class="k">{L("c_res")}</p><p class="v">Md Didarul Islam</p>'
              f'<p class="k gap">{L("c_sup")}</p><p class="v">Md Masum Billah</p><p class="s">{L("c_dept")}</p></div>')
    st.markdown(''.join(f'<div class="sbcard"><p class="k">{k}</p><p class="v">{v}</p><p class="s">{t}</p></div>'
                        for k, v, t in cards) + people, unsafe_allow_html=True)
PAGE = st.session_state.page

st.title(L('title'))
st.caption(L('subtitle'))
st.markdown('<div class="hero">' + ''.join(f'<span><b class="mono">{v}</b> {L(k)}</span>' for v, k in
            [('84.3%', 'h_stage'), ('92.5%', 'h_anemia'), ('1,018', 'h_reports'), ('0', 'h_hb')]) + '</div>',
            unsafe_allow_html=True)
note(L('disclaimer'), ACCENT)


# ---------- result pieces ----------
def bars(items, scale, signed=False, lead=None):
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
    st.caption(L('cut_f' if female else 'cut_m', s=f'{s:.1f}'))


@st.cache_data(show_spinner=False)
def explain(row_items):
    r = core.predict(load_bundle(), dict(row_items)); return core.shap_top(load_bundle(), r)


def show_result(last):
    row, printed = last['row'], last['printed']
    assert 'Printed_Hb' not in row and not any('hb' in k.lower() for k in row)  # thesis rule: Hb never goes in
    r = core.predict(B, row); female = row['Sex_Female'] == 1
    diff = last['diff']
    if all(x > 0 for x in diff) and not 85 <= sum(diff) <= 105:
        note(L('diff_warn', v=f'<span class="mono">{sum(diff):.0f}</span>'), '#CFA54A')
    if r['confident']:
        name = CLASSES[r['stage']]; head_en = name; sub = L('one_stage')
        head = f"{i18n.STAGE_BN[name]} · {name}" if LANG == 'bn' else f"{name} · {i18n.STAGE_BN[name]}"
    else:
        a, name = CLASSES[r['pair'][0]], CLASSES[r['pair'][1]]; head_en = f'{a} or {name}'; sub = L('two_stage')
        head = f"{i18n.stage(a, LANG)} {L('or')} {i18n.stage(name, LANG)}"
    st.markdown(f'<div class="card"><p class="k">{L("stage_k")}</p><h2>{head}</h2><p class="s">{sub}</p></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="stat"><span class="hb mono">{r["hb"]:.1f} g/dL</span>'
                f'<span class="m">{L("est_hb")} <span class="mono">±{r["sigma"]:.1f}</span></span></div>'
                f'<div class="stat"><span class="m">{L("anemia")} <b>{L("yes") if r["anemia"] else L("no")}</b> · '
                f'<span class="mono">{r["anemia_p"]:.0%}</span> {L("prob")}</span>'
                f'<span class="m">{L("inputs_c") if r["mode"] == "C" else L("inputs_a")}</span></div>',
                unsafe_allow_html=True)
    hb_scale(r['hb'], r['sigma'], female)

    z = flag = None
    if printed > 0:
        z = (printed - r['hb']) / r['sigma']; flag = abs(z) > K_FLAG
        m = L('printed_vs', p=f'<span class="mono">{printed:.1f}</span>', e=f'<span class="mono">{r["hb"]:.1f}</span>',
              z=f'<span class="mono">z = {z:+.1f}</span>')
        if flag: note(L('flag', m=m), ACCENT, 'flag')
        else: note(L('consistent', m=m), UP)

    t1, t2, t3 = st.tabs([L('t_prob'), L('t_why'), L('t_models')])
    with t1:
        lead = CLASSES[int(np.argmax(r['prob']))]
        bars([(i18n.stage(c, LANG), p) for c, p in zip(CLASSES, r['prob'])], 1.0, lead=i18n.stage(lead, LANG))
    with t2:
        with st.spinner(L('explaining')):
            top = explain(tuple(row.items()))
        bars(top, max(abs(x) for _, x in top) or 1, signed=True)
        st.caption(L('shap_cap'))
    with t3:
        st.dataframe(pd.Series(r['member_hb'], name='Hb (g/dL)').round(2), width='stretch')
        st.caption(L('models_cap'))

    kw = dict(r=r, row=row, classes=CLASSES, labels=B['nice_in'], stage_text=head_en,
              printed=printed or None, z=z, flag=flag, shap=top)
    d1, d2 = st.columns(2)
    d1.download_button(L('dl_pdf'), report.build(**kw, fmt='pdf'), 'anemia_result.pdf', 'application/pdf',
                       width='stretch', icon=':material/picture_as_pdf:')
    d2.download_button(L('dl_png'), report.build(**kw, fmt='png'), 'anemia_result.png', 'image/png',
                       width='stretch', icon=':material/image:')
    if LANG == 'bn': st.caption(L('dl_note'))


# ---------- tabs ----------

if PAGE == 'one':
    left, right = st.columns([5, 6], gap='large')
    with left:
        st.write(L('examples'))
        ec = st.columns(2)
        for i, (k, ex) in enumerate(EXAMPLES.items()):
            ec[i % 2].button(L(k), on_click=set_form, args=(ex, k), width='stretch', key=f'b_{k}',
                             type='primary' if st.session_state.get('ex_sel') == k else 'secondary')
        st.button(L('clear'), on_click=set_form, args=({},), key='b_clear', type='tertiary')
        with st.form('cbc', border=True):
            st.markdown(f"##### {L('sec1')}")
            c1, c2 = st.columns(2)
            c1.radio(L('sex'), ['Female', 'Male'], key='sex', format_func=lambda x: L(x), horizontal=True)
            c2.number_input(L('age'), 18, 110, key='age')
            for i, k in enumerate(['rbc', 'mcv', 'rdw', 'wbc', 'plt_']):
                lab, lo, hi, step, typ = FIELDS[k]
                (c1 if i % 2 == 0 else c2).number_input(lab, lo, hi, step=step, key=k, help=f"{L('typical')}: {typ}")
            with st.expander(L('sec2')):
                st.caption(L('sec2_help'))
                c3, c4 = st.columns(2)
                for i, k in enumerate(['neut', 'lymph', 'mono', 'eos', 'mpv', 'esr']):
                    lab, lo, hi, step, _ = FIELDS[k]
                    (c3 if i % 2 == 0 else c4).number_input(lab, lo, hi, step=step, key=k)
            with st.expander(L('sec3')):
                st.number_input(L('printed_lab'), 0.0, 25.0, step=0.1, key='printed')
            st.form_submit_button(L('predict'), type='primary', width='stretch', on_click=submit)
    with right:
        if 'last' in st.session_state: show_result(st.session_state['last'])
        else:
            steps = ''.join(f'<li><span class="mono">{i}</span>{L(k)}</li>' for i, k in enumerate(['step1', 'step2', 'step3'], 1))
            st.markdown(f'<div class="empty"><div class="ghost"><span></span></div><p>{L("empty")}</p><ol>{steps}</ol></div>',
                        unsafe_allow_html=True)

if PAGE == 'batch':
    st.write(L('b_intro')); st.caption(L('b_cols'))
    st.download_button(L('b_template'), core.template_csv(), 'cbc_template.csv', 'text/csv', icon=':material/download:')
    up = st.file_uploader(L('b_upload'), type=['csv'], key='batch')
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception:
            note(L('b_bad_file'), ACCENT, 'flag'); df = None
        if df is not None:
            rows, errors = core.batch_rows(df)
            if errors:
                with st.expander(L('b_errors', n=len(errors)), expanded=not rows):
                    st.code('\n'.join(errors), language=None)
            if not rows:
                note(L('b_none'), ACCENT, 'flag')
            else:
                out = []
                for label, row, printed in rows:
                    r = core.predict(B, row)
                    stg = CLASSES[r['stage']] if r['confident'] else f"{CLASSES[r['pair'][0]]} or {CLASSES[r['pair'][1]]}"
                    z = (printed - r['hb']) / r['sigma'] if printed == printed else np.nan
                    out.append({'ID': label, 'Stage': stg, 'Estimated_Hb': round(r['hb'], 2),
                                'Anemia': 'yes' if r['anemia'] else 'no', 'Anemia_prob': round(r['anemia_p'], 3),
                                'Inputs': 'set C' if r['mode'] == 'C' else 'set A',
                                'Printed_Hb': printed, 'z': round(z, 2) if z == z else np.nan,
                                'Flag': bool(z == z and abs(z) > K_FLAG)})
                res = pd.DataFrame(out)
                mix = res.Stage.str.split(' or ').str[-1].value_counts()
                seg = ''.join(f'<span style="flex:{mix.get(c, 0)};background:{STAGE_COLOR[c]}" title="{c}"></span>'
                              for c in CLASSES if mix.get(c, 0))
                leg = ''.join(f'<span><i style="background:{STAGE_COLOR[c]}"></i>{i18n.stage(c, LANG)} '
                              f'<b class="mono">{mix.get(c, 0)}</b></span>' for c in CLASSES)
                st.markdown(f'<div class="mix">{seg}</div><div class="leg">{leg}</div>', unsafe_allow_html=True)
                k1, k2, k3 = st.columns(3)
                for col, val, lab in [(k1, len(res), L('b_reports')), (k2, int((res.Anemia == 'yes').sum()), L('b_anemia')),
                                      (k3, int(res.Flag.sum()), L('b_flags'))]:
                    col.markdown(f'<div class="kpi mono">{val}</div><div class="kpi-l">{lab.strip()}</div>', unsafe_allow_html=True)
                if res.Flag.any():
                    st.markdown(f"##### {L('b_flag_list')}")
                    st.dataframe(res[res.Flag][['ID', 'Printed_Hb', 'Estimated_Hb', 'z', 'Stage']], hide_index=True,
                                 width='stretch')
                st.markdown(f"##### {L('b_all')}")
                st.dataframe(res, hide_index=True, width='stretch')
                st.download_button(L('b_dl'), res.to_csv(index=False), 'anemia_results.csv', 'text/csv',
                                   icon=':material/download:')

if PAGE == 'photo':
    st.write(L('p_intro'))
    note(L('p_hb'), MUTED); st.caption(L('p_privacy'))
    st.file_uploader(L('p_upload'), type=['jpg', 'jpeg', 'png', 'webp'], key='photo')
    st.button(L('p_read'), type='primary', on_click=fill_from_photo, disabled=st.session_state.get('photo') is None)
    pr = st.session_state.get('photo_result')
    if pr:
        if 'error' in pr:
            note(L('p_fail', e=pr['error']), ACCENT, 'flag')
        else:
            note(L('p_partial') if pr['missing'] else L('p_ok'), '#CFA54A' if pr['missing'] else UP)
            names = {'sex': L('sex'), 'age': L('age'), 'printed': 'Printed Hb (g/dL)', **{k: v[0] for k, v in FIELDS.items()}}
            pl, pr_ = st.columns([1, 1], gap='large')
            if st.session_state.get('photo') is not None: pl.image(st.session_state['photo'], width='stretch')
            with pr_:
                st.markdown(f"##### {L('p_found')} · <span class='mono'>{len(pr['found'])}/14</span>", unsafe_allow_html=True)
                if pr['found']:
                    st.dataframe(pd.DataFrame([(names[k], v) for k, v in pr['found'].items()], columns=['', 'Value']),
                                 hide_index=True, width='stretch')
                if pr['missing']: st.caption(L('p_missing', v=', '.join(names[k] for k in pr['missing'])))
            with st.expander(L('p_text')): st.code(pr['text'] or '-', language=None)

if PAGE == 'about':
    st.markdown(f"### {L('about')}")
    st.markdown(L('about_md'))
st.divider()
st.caption(L('footer'))
