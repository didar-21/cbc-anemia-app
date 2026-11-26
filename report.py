"""One-page result report (PDF or PNG) drawn with matplotlib. English only: matplotlib cannot shape Bangla script."""
import io
import datetime as dt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, MUTED, ACCENT, GRID = '#1F1D1B', '#6B645E', '#8E2430', '#ECE9E5'
STAGE_COLOR = {'Normal': '#5E8A6A', 'Mild': '#CFA54A', 'Moderate': '#C4743F', 'Severe': '#8E2430'}


def build(r, row, classes, labels, stage_text, printed=None, z=None, flag=False, shap=None, fmt='pdf'):
    """r: result of core.predict; row: model inputs; labels: column -> readable name."""
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 141.4); ax.axis('off')
    T = lambda x, y, s, **k: ax.text(x, y, s, color=k.pop('c', INK), va='top', **k)

    T(8, 134, 'Anemia stage from a CBC report, without Hb', size=17, weight='medium')
    T(8, 129.5, f'Research prototype, not a medical diagnosis · {dt.date.today():%d %b %Y}', size=9, c=ACCENT)

    ax.add_patch(Rectangle((8, 108), 84, 17, fc='white', ec=GRID))
    ax.add_patch(Rectangle((8, 108), 0.8, 17, fc=ACCENT, ec='none'))
    T(11, 123, 'WHO anemia stage', size=9, c=MUTED)
    T(11, 119.5, stage_text, size=20)
    T(11, 112.5, f"Estimated Hb {r['hb']:.1f} g/dL (typical error ±{r['sigma']:.1f})  ·  "
                 f"anemia {'yes' if r['anemia'] else 'no'} ({r['anemia_p']:.0%})  ·  "
                 f"{'13 inputs (set C)' if r['mode'] == 'C' else '7 inputs (set A)'}", size=9, c=MUTED)

    # Hb scale with WHO cut-offs
    female = row['Sex_Female'] == 1; cut = 12.0 if female else 13.0; lo, hi = 4.0, 18.0
    pos = lambda x: 8 + (min(max(x, lo), hi) - lo) / (hi - lo) * 84
    for a, b, n in [(lo, 8, 'Severe'), (8, 11, 'Moderate'), (11, cut, 'Mild'), (cut, hi, 'Normal')]:
        ax.add_patch(Rectangle((pos(a), 97), pos(b) - pos(a), 1.6, fc=STAGE_COLOR[n], ec='none'))
    for x in (8, 11, cut): T(pos(x), 96, f'{x:g}', size=7.5, c=MUTED, ha='center')
    h, s = r['hb'], r['sigma']
    ax.add_patch(Rectangle((pos(h - s), 96.5), pos(h + s) - pos(h - s), 2.6, fc=INK, alpha=.15, ec='none'))
    ax.add_patch(Rectangle((pos(h) - .2, 96), .4, 3.6, fc=INK, ec='none'))
    T(pos(h), 103, f'{h:.1f} g/dL', size=8.5, ha='center')
    T(8, 93, f"WHO cut-offs for {'non-pregnant women' if female else 'men'} (g/dL)", size=7.5, c=MUTED)

    y = 86
    if printed:
        T(8, y, f"Printed Hb {printed:.1f} vs estimated {h:.1f} g/dL (z = {z:+.1f}): "
                + ('FLAG, does not fit the rest of the report' if flag else 'consistent'),
          size=9.5, c=ACCENT if flag else INK, weight='medium' if flag else 'normal'); y -= 7

    # inputs table
    T(8, y, 'Inputs', size=11, weight='medium'); y -= 4.5
    shown = [('Sex' if k == 'Sex_Female' else labels.get(k, k), v) for k, v in row.items() if v == v]  # skip NaN
    for i, (n, v) in enumerate(shown):
        x, yy = (8, y - (i // 2) * 3.4) if i % 2 == 0 else (52, y - (i // 2) * 3.4)
        val = ('female' if v == 1 else 'male') if n == 'Sex' else f'{v:g}'
        T(x, yy, n, size=8.5, c=MUTED); T(x + 38, yy, val, size=8.5, ha='right', family='monospace')
    y -= ((len(shown) + 1) // 2) * 3.4 + 4

    # stage probabilities, predicted stage in the accent
    T(8, y, 'Stage probabilities', size=11, weight='medium'); y -= 4.5
    lead = max(range(len(classes)), key=lambda i: r['prob'][i])
    for i, (n, p) in enumerate(zip(classes, r['prob'])):
        T(8, y, n, size=8.5, c=MUTED)
        ax.add_patch(Rectangle((30, y - 2), 52, 1.2, fc=GRID, ec='none'))
        ax.add_patch(Rectangle((30, y - 2), 52 * p, 1.2, fc=ACCENT if i == lead else '#C9C3BC', ec='none'))
        T(92, y, f'{p:.0%}', size=8.5, ha='right', family='monospace'); y -= 3.4
    y -= 4

    if shap:
        T(8, y, 'Why? SHAP, top 5 inputs (g/dL of estimated Hb)', size=11, weight='medium'); y -= 4.5
        m = max(abs(v) for _, v in shap) or 1
        for n, v in shap:
            T(8, y, n, size=8.5, c=MUTED)
            ax.add_patch(Rectangle((56, y - 2.2), .15, 1.6, fc=MUTED, ec='none'))
            w = 26 * abs(v) / m
            ax.add_patch(Rectangle((56 if v >= 0 else 56 - w, y - 2), w, 1.2, fc='#5E8A6A' if v >= 0 else ACCENT, ec='none'))
            T(92, y, f'{v:+.2f}', size=8.5, ha='right', family='monospace'); y -= 3.4
        T(8, y - 1, 'Positive pushes the estimated Hb up (less anemia). SHAP explains the model, not the cause of anemia',
          size=7.5, c=MUTED)

    T(8, 8, 'Hb, MCH, MCHC, HCT and RDW-SD are never used as input. Thesis project, Daffodil International University, '
            'Dept. of CSE.\nResearch prototype, not a medical diagnosis. Talk to a doctor about any real report.',
      size=7.5, c=MUTED, linespacing=1.5)

    buf = io.BytesIO(); fig.savefig(buf, format=fmt, dpi=150, facecolor='#FAF9F7'); plt.close(fig)
    return buf.getvalue()
