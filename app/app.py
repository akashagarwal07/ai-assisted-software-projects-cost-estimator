"""AI-era software cost estimator (Gradio). Loads the models saved by notebook 05; never retrains.

Research Plan: AI-Era Software Cost Estimation (frozen 1 Nov 2026). Decisions D15, D16, D18, D29, D31, D33.
"""
import os, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import gradio as gr

MODELS = Path(os.environ.get('ACE_MODELS', Path(__file__).resolve().parent / 'models'))
META = json.loads((MODELS / 'estimator_metadata.json').read_text())
COCOMO = json.loads((MODELS / 'cocomo_calibration.json').read_text())
EXTRA = json.loads((MODELS / 'app_extras.json').read_text())
EST = {p: joblib.load(MODELS / 'estimator' / f'{p}.joblib') for p in META['patterns']}
QUAL = {(t, p): joblib.load(MODELS / 'quality' / f'{t}__{p}.joblib')
        for t in ('td_ratio_pct', 'defect_density') for p in META['patterns']}

LEVELS = META['usage_levels']                                  # None / Low / Medium / High (notebook 04)
RAMP = {int(k): v for k, v in META['adoption_ramp'].items()}   # first three GenAI sprints ramp up
TR = META['training_ranges']
REQUIRED, OPTIONAL = META['required_inputs'], META['optional_inputs']
HPD_TRAIN = META['hours_per_day_training']                     # 8 h/day (D1)
SPRINT_DAYS = META['sprint_length_days_training']              # 10 working days
HOURS_PER_PM = 152                                             # COCOMO II manual, Section 6
CPLX_EM = {1: 0.73, 2: 0.87, 3: 1.00, 4: 1.17, 5: 1.34}        # COCOMO II Table 20, mapping D8
MAX_SPRINTS = 200
NOT_KNOWN = 'Not known'
OTHER = 'Other (not in the data)'
LABELS = {'num_devs': 'Team size', 'complexity': 'Complexity', 'usage': 'AI usage', 'sprint': 'Sprint index',
          'domain': 'Domain', 'methodology': 'Methodology', 'ai_maturity': 'AI maturity'}


def choose_pattern(given):
    """The model trained on exactly the inputs the user gave (D15)."""
    want = set(REQUIRED) | set(given)
    for name, feats in META['patterns'].items():
        if set(feats) == want:
            return name
    raise ValueError(f'No model for inputs {sorted(want)}')


def sprint_rows(n, devs, cplx, usage, dom, met, aim):
    k = np.arange(1, n + 1)
    return pd.DataFrame({'num_devs': int(devs), 'complexity': int(cplx),
                         'usage': usage * np.array([RAMP.get(int(i), 1.0) for i in k]), 'sprint': k,
                         'domain': dom, 'methodology': met, 'ai_maturity': aim})


def predict_hps(bundle, rows):
    """Hours per story point: seed-averaged log prediction x Duan smearing factor (notebook 05)."""
    X = rows[bundle['features']]
    return np.exp(np.mean([m.predict(X) for m in bundle['models']], axis=0)) * bundle['smear']


def linear_shap(bundle, rows, weights):
    """Exact SHAP values for a linear model: coef x (transformed x - training mean), grouped by input."""
    bg = np.asarray(EXTRA['shap_background'][bundle['pattern']])
    phi = 0
    for m in bundle['models']:
        pre, lin = m.named_steps['pre'], m.named_steps['m']
        Z = pre.transform(rows[bundle['features']])
        phi = phi + (Z - bg) * lin.coef_
    phi = phi / len(bundle['models'])
    names = pre.get_feature_names_out()
    out = {}
    for j, nm in enumerate(names):
        feat = next(f for f in bundle['features'] if nm.split('__', 1)[1] == f or nm.split('__', 1)[1].startswith(f + '_'))
        out[feat] = out.get(feat, 0.0) + float(np.average(phi[:, j], weights=weights))
    return out


def estimate_core(story_points, devs, cplx, usage_value, domain=None, methodology=None, ai_maturity=None,
                  hours_per_day=HPD_TRAIN, sprint_days=SPRINT_DAYS):
    """Plan sprint by sprint until the planned story points are delivered. Returns a dict of results."""
    given = [f for f, v in (('domain', domain), ('methodology', methodology), ('ai_maturity', ai_maturity)) if v is not None]
    pattern = choose_pattern(given)
    b = EST[pattern]
    rows = sprint_rows(MAX_SPRINTS, devs, cplx, usage_value, domain, methodology, ai_maturity)
    hps = predict_hps(b, rows)
    capacity = devs * HPD_TRAIN * sprint_days                  # team hours per sprint, training basis
    velocity = capacity / hps
    cum = np.cumsum(velocity)
    if cum[-1] < story_points:
        raise ValueError(f'More than {MAX_SPRINTS} sprints would be needed.')
    n = int(np.searchsorted(cum, story_points) + 1)
    sp = velocity[:n].copy()
    sp[-1] = story_points - (cum[n - 2] if n > 1 else 0.0)
    scale = hours_per_day / HPD_TRAIN                          # hours scale with the working day; days do not
    hours = float(np.sum(hps[:n] * sp)) * scale
    q = b['q_log_95']
    res = {'pattern': pattern, 'n_sprints': n, 'hours': hours, 'hours_lo': hours * math.exp(-q), 'hours_hi': hours * math.exp(q),
           'plan': pd.DataFrame({'Sprint': np.arange(1, n + 1), 'AI usage': rows.usage[:n].round(3),
                                 'Hours per SP': (hps[:n] * scale).round(2), 'Story points': sp.round(1),
                                 'Hours': (hps[:n] * sp * scale).round(0)}),
           'shap': linear_shap(b, rows.iloc[:n], sp)}
    # Quality indicators, information only (D29); defects are not converted to hours (D33)
    for t in ('td_ratio_pct', 'defect_density'):
        qb = QUAL[(t, pattern)]
        v = float(np.average(np.mean([m.predict(rows.iloc[:n][qb['features']]) for m in qb['models']], axis=0), weights=sp))
        res[t] = (v, max(v - qb['q_abs_95'], 0.0), v + qb['q_abs_95'])
    # Traditional comparator: COCOMO II calibrated on the pre-GenAI projects (D31); TOOL and other drivers Nominal
    pm = lambda A: A * story_points ** COCOMO['E_nominal'] * CPLX_EM[int(cplx)]
    res['cocomo'] = tuple(pm(A) * HOURS_PER_PM * scale for A in (COCOMO['A_only'], *COCOMO['A_only_ci95']))
    # Range warnings
    w = []
    if not TR['num_devs'][0] <= devs <= TR['num_devs'][1]:
        w.append(f"Team size {devs} is outside the training range {TR['num_devs'][0]}-{TR['num_devs'][1]}.")
    if n > TR['max_sprint_index']:
        w.append(f"The plan needs {n} sprints; the training projects had at most {TR['max_sprint_index']}.")
    if sprint_days != SPRINT_DAYS:
        w.append(f'Sprints of {sprint_days:g} working days; the training sprints were {SPRINT_DAYS}. Effort is unaffected; duration is in these sprints.')
    lo_sp, hi_sp = EXTRA['project_story_points_range']
    if not lo_sp <= story_points <= hi_sp:
        w.append(f'{story_points:g} story points is outside the training range {lo_sp:g}-{hi_sp:g} per project.')
    res['warnings'] = w
    return res


def _fmt(x):
    return f'{x:,.0f}'


def run(story_points, devs, cplx, usage_level, domain, methodology, ai_maturity, hours_per_day, rate, currency,
        seats, months, price, api_cost, review_share):
    try:
        if not story_points or story_points <= 0 or not devs or devs <= 0:
            raise ValueError('Planned story points and team size are required and must be positive.')
        dom = None if domain in (None, NOT_KNOWN, OTHER) else domain
        met = None if methodology in (None, NOT_KNOWN, OTHER) else methodology
        aim = None if ai_maturity in (None, NOT_KNOWN) else int(ai_maturity)
        hpd = float(hours_per_day) if hours_per_day else HPD_TRAIN
        r = estimate_core(float(story_points), int(devs), int(cplx), LEVELS[usage_level], dom, met, aim, hpd)
    except Exception as e:  # shown to the user rather than crashing the app
        return f'**Could not estimate:** {e}', None, None
    cur = (currency or '').strip()
    missing = [LABELS[f] for f in OPTIONAL if f not in META['patterns'][r['pattern']]]
    md = [f"### Effort: **{_fmt(r['hours'])} person-hours** (95% prediction interval {_fmt(r['hours_lo'])} to {_fmt(r['hours_hi'])})",
          f"Duration: **{r['n_sprints']} sprints** of {SPRINT_DAYS} working days for a team of {int(devs)}."]
    if rate:
        c, lo, hi = (r[k] * float(rate) for k in ('hours', 'hours_lo', 'hours_hi'))
        lic = float(seats or 0) * float(months if months else r['n_sprints'] * 14 / 30.44) * float(price or 0)
        api = float(api_cost or 0)
        md += [f"### Cost: **{_fmt(c + lic + api)} {cur}** (95% interval {_fmt(lo + lic + api)} to {_fmt(hi + lic + api)})",
               '\n'.join(['| Part (D18) | Amount |', '|---|---|',
                          f"| Development effort (includes reviewing AI-generated code, prompting and the slower first sprints) | {_fmt(c)} {cur} |",
                          f"| AI tool licences (seats x months x price) | {_fmt(lic)} {cur} |", f"| API usage | {_fmt(api)} {cur} |"])]
        if seats and not months:
            md.append('Licence months were taken from the duration (one sprint = 2 calendar weeks).')
    else:
        md.append('No hourly rate given, so effort only is shown.')
    if review_share:
        md.append(f"What-if: at {float(review_share):g}% review overhead, about {_fmt(r['hours'] * float(review_share) / 100)} of these hours "
                  'would be reviewing AI output. This is already inside the effort above, not added to it.')
    td, dd = r['td_ratio_pct'], r['defect_density']
    md += ['#### Quality indicators (for information only; not added to any total)',
           f"- Technical-debt ratio: {td[0]:.1f}% (95% interval {td[1]:.1f}-{td[2]:.1f}%), which implies about "
           f"{_fmt(td[0] / 100 * r['hours'])} remediation hours (SonarQube definition: remediation cost / development cost).",
           f"- Defect density: {dd[0]:.3f} defects per SP (95% interval {dd[1]:.3f}-{dd[2]:.3f}), about {dd[0] * story_points:.0f} defects. "
           'No model beat the median for this target, so it does not vary with the inputs.',
           f"#### Traditional estimate (COCOMO II, calibrated on pre-GenAI projects)",
           f"{_fmt(r['cocomo'][0])} person-hours (calibration interval {_fmt(r['cocomo'][1])} to {_fmt(r['cocomo'][2])}). "
           'COCOMO has no AI-usage input, so this is what a pre-GenAI estimate would say.',
           f"#### Inputs used",
           f"Model: `{r['pattern']}`. " + (f"Missing optional inputs: {', '.join(missing)}. The interval is wider when inputs are missing."
                                           if missing else 'All optional inputs given.')]
    if r['warnings']:
        md += ['#### Warnings'] + [f'- {x}' for x in r['warnings']]
    drivers = (pd.DataFrame([{'Input': LABELS[k], 'Effect on hours per SP vs an average training sprint': f'{(math.exp(v) - 1) * 100:+.1f}%'}
                             for k, v in sorted(r['shap'].items(), key=lambda kv: -abs(kv[1]))]))
    return '\n\n'.join(md), drivers, r['plan']


def build_demo():
    with gr.Blocks(title='AI-era cost estimator') as demo:
        gr.Markdown('# AI-era software cost estimator\nEffort and cost with a 95% prediction interval. Four inputs are required; '
                    'the rest are optional, and a separate model is used for whatever you leave out.')
        with gr.Row():
            with gr.Column():
                gr.Markdown('**Required**')
                sp = gr.Number(label='Planned size (story points)', value=400)
                devs = gr.Number(label='Team size (developers)', value=6, precision=0)
                cplx = gr.Slider(1, 5, value=3, step=1, label='Complexity (1-5)')
                use = gr.Dropdown(list(LEVELS), value='Medium', label='Planned AI usage level')
                gr.Markdown('**Optional**')
                dom = gr.Dropdown([NOT_KNOWN] + TR['domains'] + [OTHER], value=NOT_KNOWN, label='Domain')
                met = gr.Dropdown([NOT_KNOWN] + TR['methodologies'] + [OTHER], value=NOT_KNOWN, label='Methodology')
                aim = gr.Dropdown([NOT_KNOWN] + [str(i) for i in range(TR['ai_maturity'][0], TR['ai_maturity'][1] + 1)],
                                  value=NOT_KNOWN, label='AI maturity (0-3)')
                hpd = gr.Number(label='Hours per day', value=HPD_TRAIN)
                with gr.Accordion('Cost inputs', open=False):
                    rate = gr.Number(label='Hourly rate', value=None)
                    cur = gr.Textbox(label='Currency', value='')
                    seats = gr.Number(label='AI tool seats', value=None)
                    months = gr.Number(label='Licence months (blank = from duration)', value=None)
                    price = gr.Number(label='Price per seat per month', value=None)
                    api = gr.Number(label='API usage cost (total)', value=None)
                    rev = gr.Number(label='Review-overhead share, % (what-if only)', value=None)
                go = gr.Button('Estimate', variant='primary')
            with gr.Column():
                out = gr.Markdown()
                drv = gr.Dataframe(label='Main drivers of this estimate (SHAP values)', interactive=False)
                plan = gr.Dataframe(label='Sprint plan', interactive=False)
        go.click(run, [sp, devs, cplx, use, dom, met, aim, hpd, rate, cur, seats, months, price, api, rev], [out, drv, plan])
    return demo


if __name__ == '__main__':
    build_demo().launch()
