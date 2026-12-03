"""Independent reference model and randomized test suite for the CAPEX Calculator.
Equations follow Eqs. (1)-(11) of the paper. Usage:
  python capex_validation.py generate            -> capex_validation_suite.xlsx
  python capex_validation.py analyze FILE.xlsx   -> error statistics + histograms
"""
import sys, math, json
import numpy as np
import pandas as pd

SEED = 2026          # random seed of the test-suite generator (report it in the paper)
N_RANDOM = 60        # realistic random cases
# ---------------------------------------------------------------- reference model
def wacc(D, E, Kd, Ke, T):
    V = D + E
    return (E / V) * Ke + (D / V) * Kd * (1 - T)

def project(c):
    """Return dict with WACC, FCFF[t], FCFE[t], t=1..N (independent of the spreadsheet)."""
    N = int(c['N']); D, E = c['D'], c['E']; V = D + E
    T, Kd, Ke = c['T'], c['Kd'], c['Ke']
    r = wacc(D, E, Kd, Ke, T)
    t = np.arange(1, N + 1)
    cogs = c['COGS1'] * (1 + c['g_COGS']) ** (t - 1)
    rev = cogs * (1 + c['margin'])                     # margin = markup over COGS (Section 3.3.6)
    opex = c['OpEx1'] * (1 + c['infl']) ** (t - 1)     # inflation-adjusted expenses (Section 3.3.5)
    ebitda = rev - cogs - opex                         # Eq. (2)
    dep = np.where(t <= c['L_new'], c['C_new'] / c['L_new'], 0.0) \
        + np.where(t <= c['L_prev'], c['BV_prev'] / c['L_prev'], 0.0)   # Eq. (3), straight line, no salvage
    ebit = ebitda - dep                                # Eq. (4)
    tax = T * ebit                                     # Eq. (5)
    fcff = ebit - tax + dep                            # Eq. (6)
    nd = int(c['n_d'])
    bal_prev = np.array([D - D / nd * (k - 1) if k <= nd else 0.0 for k in t])
    P = np.where(t <= nd, D / nd, 0.0)                 # equal principal, Eq. (7)
    inte = Kd * bal_prev
    fcfe = fcff - inte * (1 - T) - P                   # Eq. (8)
    return dict(WACC=r, FCFF=fcff, FCFE=fcfe, I0_FCFF=c['C_new'] + c['NWC0'], I0_FCFE=E)

def npv(rate, I0, cf):
    t = np.arange(1, len(cf) + 1)
    return -I0 + float(np.sum(np.asarray(cf) / (1 + rate) ** t))

def irr(I0, cf):
    """Lowest real IRR in (-0.99, 100] by sign-change scan + bisection; returns (irr, n_roots)."""
    f = lambda x: npv(x, I0, cf)
    grid = np.concatenate([np.linspace(-0.99, 1.0, 4000), np.linspace(1.0, 100, 4000)[1:]])
    vals = [f(x) for x in grid]
    roots = []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa == 0: roots.append(a)
        elif fa * fb < 0:
            lo, hi = a, b
            for _ in range(200):
                mid = (lo + hi) / 2
                if f(lo) * f(mid) <= 0: hi = mid
                else: lo = mid
            roots.append((lo + hi) / 2)
    return (roots[0] if roots else float('nan')), len(roots)

def payback(I0, cf):
    cum = 0.0
    for k, x in enumerate(cf, start=1):
        if cum + x >= I0 and x > 0:
            return (k - 1) + (I0 - cum) / x          # Eq. (9)
        cum += x
    return float('nan')                              # never recovered

def evaluate(c):
    p = project(c); r = p['WACC']; out = {'WACC': r}
    for kind in ('FCFF', 'FCFE'):
        I0 = p['I0_' + kind]; cf = p[kind]
        out['NPV_' + kind] = npv(r, I0, cf)
        i, n = irr(I0, cf)
        out['IRR_' + kind] = i; out['nroots_' + kind] = n
        out['PP_' + kind] = payback(I0, cf)
    return out, p

# ---------------------------------------------------------------- test-suite generator
def base_case(rng, V, lev, N, **kw):
    D = V * lev; E = V - D
    Kd = rng.uniform(0.05, 0.15); Ke = rng.uniform(Kd + 0.02, 0.25)
    nwc = rng.uniform(0.1, 0.4) * V
    Rev1 = rng.uniform(0.8, 2.0) * V
    margin = rng.uniform(0.3, 0.8)
    c = dict(N=N, D=D, E=E, Kd=Kd, Ke=Ke, T=rng.uniform(0.1, 0.3),
             C_new=V - nwc, NWC0=nwc, BV_prev=rng.uniform(0, 0.3) * V,
             L_prev=int(rng.integers(2, 11)), L_new=int(rng.integers(5, 21)),
             n_d=int(rng.integers(2, max(3, min(N, 10) + 1))),
             COGS1=Rev1 / (1 + margin), margin=margin, g_COGS=rng.uniform(-0.02, 0.10),
             OpEx1=rng.uniform(0.05, 0.20) * Rev1, infl=rng.uniform(0.01, 0.10))
    c.update(kw); c['n_d'] = int(min(c['n_d'], c['N'])) if c['N'] >= 1 else 1
    return c

def generate(seed=SEED):
    rng = np.random.default_rng(seed); cases = []
    for _ in range(N_RANDOM):
        V = 10 ** rng.uniform(8.7, 10.0)
        cases.append(('typical', base_case(rng, V, rng.uniform(0, 0.7), int(rng.integers(3, 16)))))
    def add(cat, k, **fn):
        for _ in range(k):
            V = fn.pop('V', None) if False else 10 ** rng.uniform(8.7, 10.0)
            cases.append((cat, base_case(rng, V, **{'lev': rng.uniform(0.2, 0.6), 'N': 10, **fn})))
    for _ in range(10):   # extreme leverage
        V = 10 ** rng.uniform(8.7, 10.0); cases.append(('high leverage', base_case(rng, V, rng.uniform(0.90, 0.99), int(rng.integers(5, 16)))))
    for _ in range(4):   # no debt
        V = 10 ** rng.uniform(8.7, 10.0); cases.append(('zero debt', base_case(rng, V, 0.0, int(rng.integers(5, 16)))))
    for _ in range(4):   # all-negative cash flows (OpEx exceeds gross profit)
        V = 10 ** rng.uniform(8.7, 10.0); c = base_case(rng, V, rng.uniform(0.2, 0.6), int(rng.integers(5, 16)))
        c['OpEx1'] = (c['COGS1'] * c['margin']) * rng.uniform(1.5, 3.0); cases.append(('negative cash flow', c))
    for _ in range(4):   # sign change over time (loss first, profit later)
        V = 10 ** rng.uniform(8.7, 10.0); c = base_case(rng, V, rng.uniform(0.2, 0.6), int(rng.integers(8, 16)))
        c['OpEx1'] = (c['COGS1'] * c['margin']) * 1.3; c['g_COGS'] = 0.25; c['infl'] = 0.0; cases.append(('sign change', c))
    for N in (20, 25, 30, 30, 30, 30):
        V = 10 ** rng.uniform(8.7, 10.0); cases.append(('long horizon', base_case(rng, V, rng.uniform(0.2, 0.6), N)))
    for kw in (dict(Kd=0.30, Ke=0.40), dict(Kd=0.35, Ke=0.45), dict(Kd=0.001, Ke=0.005), dict(T=0.0), dict(T=0.45), dict(T=0.0, Kd=0.30, Ke=0.40)):
        V = 10 ** rng.uniform(8.7, 10.0); cases.append(('extreme rates/tax', base_case(rng, V, rng.uniform(0.2, 0.6), 10, **kw)))
    for V in (1e5, 5e5, 1e11, 1e12):
        cases.append(('extreme scale', base_case(rng, V, rng.uniform(0.2, 0.6), 10)))
    for N in (1, 2):
        V = 10 ** rng.uniform(8.7, 10.0); cases.append(('short horizon', base_case(rng, V, rng.uniform(0.2, 0.6), N)))
    rows = []
    for i, (cat, c) in enumerate(cases, start=1):
        rows.append({'case': i, 'category': cat, **c})
    return pd.DataFrame(rows)

METRICS = ['WACC', 'NPV_FCFF', 'IRR_FCFF', 'PP_FCFF', 'NPV_FCFE', 'IRR_FCFE', 'PP_FCFE']
def write_suite(path='capex_validation_suite.xlsx'):
    inp = generate(); ref = []
    for _, row in inp.iterrows():
        out, _ = evaluate(row.to_dict()); out['case'] = int(row['case']); ref.append(out)
    ref = pd.DataFrame(ref)[['case'] + METRICS + ['nroots_FCFF', 'nroots_FCFE']]
    tmpl = pd.DataFrame({'case': inp['case']}); 
    for m in METRICS: tmpl[m] = np.nan
    notes = pd.DataFrame({'item': ['seed', 'cases', 'WACC', 'discount rate', 'depreciation', 'loan', 'payback', 'IRR', 'N/A', 'units'],
        'definition': [SEED, len(inp), 'Eq. (1)', 'WACC for FCFF and FCFE (Eq. 10)', 'straight-line, no salvage value, Eq. (3)',
          'equal principal D/n_d, interest on declining balance, Eqs. (7)-(8)', 'simple payback with linear interpolation, Eq. (9)',
          'lowest real root in (-99%, 10000%]; nroots = number of sign changes found', 'leave blank / "N/A" when the calculator reports no IRR or no payback',
          'rates as fractions (0.12 = 12%), money in currency units, PP in years']})
    with pd.ExcelWriter(path) as xw:
        inp.to_excel(xw, sheet_name='Inputs', index=False); ref.to_excel(xw, sheet_name='Reference', index=False)
        tmpl.to_excel(xw, sheet_name='Calculator_Output', index=False); notes.to_excel(xw, sheet_name='Notes', index=False)
    return inp, ref

# ---------------------------------------------------------------- error analysis
def analyze(path, tol_rel=1e-6):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ref = pd.read_excel(path, sheet_name='Reference'); sysd = pd.read_excel(path, sheet_name='Calculator_Output')
    inp = pd.read_excel(path, sheet_name='Inputs')[['case', 'category']]
    m = ref.merge(sysd, on='case', suffixes=('_ref', '_sys')).merge(inp, on='case')
    rows = []; fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.8), dpi=300); axes = axes.ravel()
    for ax, k in zip(axes, METRICS):
        a = m[k + '_ref'].astype(float); b = pd.to_numeric(m[k + '_sys'], errors='coerce')
        both = a.notna() & b.notna()
        na_match = int((a.isna() & b.isna()).sum()); na_mis = int((a.isna() ^ b.isna()).sum())
        ae = (a[both] - b[both]).abs(); re_ = ae / np.maximum(a[both].abs(), 1.0)
        rows.append({'metric': k, 'compared': int(both.sum()), 'N/A agree': na_match, 'N/A disagree': na_mis,
                     'max abs error': ae.max() if len(ae) else np.nan, 'mean abs error': ae.mean() if len(ae) else np.nan,
                     'max rel error': re_.max() if len(re_) else np.nan, 'median rel error': re_.median() if len(re_) else np.nan,
                     'P95 rel error': re_.quantile(0.95) if len(re_) else np.nan,
                     f'within {tol_rel:g}': int((re_ <= tol_rel).sum())})
        ax.hist(np.log10(re_.clip(lower=1e-16)), bins=20, color='#4c72b0', edgecolor='white', linewidth=0.3)
        ax.set_title(k.replace('_', ' '), fontsize=6.5); ax.tick_params(labelsize=5.5)
        ax.set_xlabel('log10 relative error', fontsize=5.5); ax.set_ylabel('cases', fontsize=5.5)
    for ax in axes[len(METRICS):]: ax.axis('off')
    fig.tight_layout(); fig.savefig('error_histograms.png'); 
    summ = pd.DataFrame(rows); summ.to_csv('error_summary.csv', index=False)
    bycat = []
    for k in METRICS:
        a = m[k + '_ref'].astype(float); b = pd.to_numeric(m[k + '_sys'], errors='coerce'); both = a.notna() & b.notna()
        r = (a - b).abs() / np.maximum(a.abs(), 1.0); bycat.append(r[both].groupby(m['category'][both]).max().rename(k))
    pd.concat(bycat, axis=1).to_csv('max_rel_error_by_category.csv')
    return summ

if __name__ == '__main__':
    if sys.argv[1] == 'generate':
        inp, ref = write_suite(); print(inp.shape, ref.shape); print(inp.category.value_counts())
    elif sys.argv[1] == 'analyze':
        print(analyze(sys.argv[2]).to_string())
