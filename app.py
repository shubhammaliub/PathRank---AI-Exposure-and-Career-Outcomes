"""PathRank: a data product for the AI-exposure and career-outcome project (CSE 4/587 Phase 4).

Run:   streamlit run app.py        (from src/phase4, after `python train_model.py` or with the shipped artifacts/)

Tabs
  1. Check my path      - enter the job you want, your field and credential; get a verdict, rank,
                          model-based odds and recommended changes (model what-ifs)
  2. Explore the market - filter and compare all 132 occupations; AI exposure vs outcome charts
  3. Upload your data   - upload your own CSV of programs; it is cleaned, scored by the model and,
                          if outcome columns are present, the model is evaluated on it
  4. About the model    - which Phase 2 model is used, tuning, evaluation, statistical tests
"""
import io
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import pathrank_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
BLUE, NAVY, GOLD, TEAL, GREY = "#005BBB", "#002F56", "#FFC72C", "#00A69C", "#B7C0CB"
ZONE_COLORS = {"A": BLUE, "B": TEAL, "C": GREY}

st.set_page_config(page_title="PathRank | AI exposure and career outcomes", page_icon="📊", layout="wide")


# -----------------------------------------------------------------------------
# Data and model
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(ART, "model.joblib"))
    occ = pd.read_csv(os.path.join(ART, "occupations.csv"), dtype={core.GROUP_COL: str})
    prof = pd.read_csv(os.path.join(ART, "profiles.csv"), dtype={core.GROUP_COL: str})
    tiers = pd.read_csv(os.path.join(ART, "ai_tiers.csv"))
    imp = pd.read_csv(os.path.join(ART, "feature_importance.csv"))
    metrics = json.load(open(os.path.join(ART, "metrics.json")))
    ref = json.load(open(os.path.join(ART, "reference.json")))
    return model, occ, prof, tiers, imp, metrics, ref


if not os.path.exists(os.path.join(ART, "model.joblib")):
    st.error("No model artifacts found. Run `python train_model.py` in src/phase4 first.")
    st.stop()
model, occ, prof, tiers, imp, metrics, ref = load_artifacts()
N = len(occ)
FIELDS = sorted(prof["cip_family_title"].dropna().unique())
CREDS = [c for c in core.CREDENTIAL_ORDER if c in set(prof["credential_name"])]


# -----------------------------------------------------------------------------
# Look and feel (university-site style; not an official UB site)
# -----------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto+Condensed:wght@500;700&family=Roboto:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: Roboto, Arial, sans-serif; }}
h1, h2, h3, h4 {{ font-family: "Roboto Condensed", Arial, sans-serif !important; color: {NAVY}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1rem; max-width: 1240px; }}
.util {{ background:{NAVY}; color:#cfe0f2; font-size:14px; padding:8px 18px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin:0 -1rem; }}
.brandbar {{ display:flex; align-items:center; gap:14px; padding:14px 2px; border-bottom:1px solid #d9e0e8; margin-bottom:0; }}
.mark {{ width:44px; height:44px; background:{BLUE}; display:grid; place-items:center; }}
.brandbar b {{ font:700 26px/1 "Roboto Condensed",sans-serif; color:{BLUE}; display:block; }}
.brandbar small {{ color:#4a5563; font-size:14px; }}
.hero {{ background:{BLUE}; color:#fff; padding:28px 28px 22px; margin:0 -1rem 8px; }}
.hero h1 {{ color:#fff; font-size:44px; margin:0 0 8px; line-height:1.05; }}
.hero p {{ color:#e3eefa; font-size:17px; max-width:56em; margin:0; }}
.verdict {{ padding:14px 16px; border-left:6px solid {BLUE}; background:#f2f5f9; margin-bottom:10px; }}
.verdict.good {{ border-color:#2e7d32; }} .verdict.ok {{ border-color:{GOLD}; }} .verdict.weak {{ border-color:#c62828; }}
.verdict b {{ font:700 22px "Roboto Condensed",sans-serif; color:#1b1f24; }}
.verdict p {{ margin:4px 0 0; color:#4a5563; }}
.rank {{ font:700 76px/0.95 "Roboto Condensed",sans-serif; color:{BLUE}; }}
.rank span {{ font-size:26px; color:#4a5563; font-weight:500; }}
.zone {{ display:inline-block; padding:3px 10px; color:#fff; font-weight:700; font-size:13px; }}
.zone.A {{ background:{BLUE}; }} .zone.B {{ background:{TEAL}; }} .zone.C {{ background:{GREY}; color:#1b1f24; }}
.rec {{ border-top:1px solid #d9e0e8; padding:10px 0; }}
.rec b {{ display:block; color:#1b1f24; }} .rec span.tag {{ font-size:12px; font-weight:700; color:{BLUE}; text-transform:none; }}
.rec small {{ color:#4a5563; font-size:15px; }}
.stats {{ background:{NAVY}; color:#fff; padding:22px 24px; margin:18px -1rem; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:18px; }}
.stats b {{ display:block; font:700 40px/1 "Roboto Condensed",sans-serif; color:{GOLD}; }}
.stats span {{ color:#d6e4f2; font-size:14px; }}
.foot {{ background:{NAVY}; color:#a9c1da; font-size:13px; padding:18px 24px; margin:24px -1rem 0; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 3px solid {BLUE}; }}
.stTabs [data-baseweb="tab"] {{ font-family:"Roboto Condensed",sans-serif; font-size:17px; font-weight:700; padding:10px 22px !important; background:#f2f5f9; height:auto; }}
.stTabs [data-baseweb="tab-list"] {{ padding-left: 2px; }}
.stTabs [data-baseweb="tab"] p {{ font-size:17px; font-weight:700; white-space:nowrap; }}
.stTabs [aria-selected="true"] {{ background:{BLUE} !important; color:#fff !important; }}
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {{ background:{BLUE}; color:#fff; border:0; border-radius:0; font-weight:700; min-height:44px; }}
div.stFormSubmitButton > button {{ background:{GOLD}; color:{NAVY}; width:100%; }}
@media (max-width: 800px) {{ .stats {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .hero h1 {{ font-size:32px; }} }}
</style>
<div class="util"><span>CSE 4/587 Data-Intensive Computing · Phase 4 data product</span><span>Students · Workers · Advisors</span></div>
<div class="brandbar"><span class="mark"><svg width="26" height="26" viewBox="0 0 26 26"><rect x="2" y="16" width="5" height="8" fill="#fff" opacity=".55"/><rect x="10.5" y="10" width="5" height="14" fill="#fff" opacity=".8"/><rect x="19" y="3" width="5" height="21" fill="{GOLD}"/></svg></span>
<span><b>PathRank</b><small>AI exposure and career outcomes across U.S. college programs</small></span></div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Check my path", "Explore the market", "Upload your data", "About the model"])


def money(v):
    return f"${v:,.0f}"


# =============================================================================
# 1. Check my path
# =============================================================================
with tab1:
    st.markdown("""<div class="hero"><h1>Is the job you want a good bet?</h1>
    <p>Enter the job you want, what you study and the credential you have or plan. PathRank ranks that path among
    132 occupations by wages, job growth and openings, runs the trained random forest on programs that match your
    choices, and shows which changes are linked to stronger outcomes.</p></div>""", unsafe_allow_html=True)

    names = sorted(occ[core.OCC_COL])
    left, right = st.columns([0.85, 1.6], gap="large")
    with left:
        with st.form("person"):
            job = st.selectbox("Job you want", names, index=names.index("Graphic designers"),
                               help="Type to search all 132 occupations.")
            field = st.selectbox("Your field of study", ["Not sure yet / any field"] + FIELDS,
                                 index=1 + FIELDS.index("Visual and Performing Arts"))
            cred = st.selectbox("Credential you have or plan", ["Not sure yet / any credential"] + CREDS,
                                index=1 + CREDS.index("Bachelor's Degree"))
            st.form_submit_button("Check my path")
        st.caption("Rankings describe the job market for a career path, not you. Model odds reflect patterns in "
                   "the data, not causes.")

    f = None if field.startswith("Not sure") else field
    c = None if cred.startswith("Not sure") else cred
    soc = occ.loc[occ[core.OCC_COL] == job, core.GROUP_COL].iloc[0]
    rep = core.person_report(occ, prof, soc, f, c)
    p = rep["occupation"]
    with right:
        k, title, text = rep["verdict"]
        st.markdown(f'<div class="verdict {k}"><b>{title}</b><p>{text}</p></div>', unsafe_allow_html=True)
        a, b = st.columns([1.4, 1])
        a.markdown(f"### {p[core.OCC_COL]}\n<span class='zone {p['zone']}'>{core.ZONE_NAMES[p['zone']]}</span>",
                   unsafe_allow_html=True)
        b.markdown(f"<div class='rank' style='text-align:right'>#{p['rank']} <span>of {N}</span></div>"
                   f"<div style='text-align:right;color:#4a5563'>{core.ordinal(p['percentile'])} percentile</div>",
                   unsafe_allow_html=True)

        lad = occ.sort_values("rank")
        colors = [GOLD if s == soc else ZONE_COLORS[z] for s, z in zip(lad[core.GROUP_COL], lad["zone"])]
        fig = go.Figure(go.Bar(x=lad["rank"], y=lad["average_career_score"], marker_color=colors,
                               customdata=lad[[core.OCC_COL, "median_wage"]],
                               hovertemplate="#%{x} %{customdata[0]}<br>score %{y:.2f}<br>wage $%{customdata[1]:,.0f}<extra></extra>"))
        fig.add_vline(x=p["rank"], line_color=NAVY, line_width=2, line_dash="dot")
        fig.add_annotation(x=p["rank"], y=1, yref="paper", text=f"you: #{p['rank']}", showarrow=False,
                           yanchor="bottom", font=dict(color=NAVY, size=13), bgcolor=GOLD)
        fig.update_layout(height=190, margin=dict(l=0, r=0, t=24, b=0), bargap=0.1, plot_bgcolor="white",
                          xaxis=dict(title=None, showticklabels=False), yaxis=dict(title="career score", showgrid=False))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Median wage", money(p["median_wage"]))
        m2.metric("Job growth to 2034", f"{p['projected_growth']:+.2f}%")
        m3.metric("Openings a year", f"{p['annual_openings']:,.1f}K")
        m4.metric("AI exposure (0–1)", f"{p['ai_exposure']:.2f}")

        st.markdown(f"**Your strongest-tier odds: {rep['odds']:.0%}**")
        st.progress(min(max(rep["odds"], 0.0), 1.0))
        st.caption(f"Random forest probability averaged over {rep['odds_programs']:,} programs matching {rep['basis']}.")

        st.markdown("#### What you can change")
        for tag, head, body in rep["recommendations"]:
            st.markdown(f"<div class='rec'><span class='tag'>{tag}</span><b>{head}</b><small>{body}</small></div>",
                        unsafe_allow_html=True)

    st.markdown("#### What-if: how your odds change with credential and field")
    rows = prof[prof[core.GROUP_COL] == soc]
    w1, w2 = st.columns(2)
    by_c = (rows.groupby("credential_name")
                .apply(lambda g: pd.Series({"odds": np.average(g["strong_probability"], weights=g["programs"]),
                                            "programs": g["programs"].sum()}), include_groups=False)
                .reset_index())
    by_c = by_c[by_c["programs"] >= 20]
    by_c["yours"] = by_c["credential_name"] == c
    fig = px.bar(by_c.sort_values("odds"), x="odds", y="credential_name", orientation="h",
                 color="yours", color_discrete_map={True: GOLD, False: BLUE}, hover_data={"programs": True, "yours": False},
                 labels={"odds": "strongest-tier odds", "credential_name": ""}, title="By credential (all fields)")
    fig.update_layout(height=320, showlegend=False, xaxis_tickformat=".0%", margin=dict(l=0, r=10, t=40, b=0),
                      yaxis=dict(categoryorder="total ascending"))
    w1.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    by_f = (rows.groupby("cip_family_title")
                .apply(lambda g: pd.Series({"odds": np.average(g["strong_probability"], weights=g["programs"]),
                                            "programs": g["programs"].sum()}), include_groups=False)
                .reset_index())
    by_f = by_f[by_f["programs"] >= 20].sort_values("programs", ascending=False).head(10)
    by_f["yours"] = by_f["cip_family_title"] == f
    fig = px.bar(by_f.sort_values("odds"), x="odds", y="cip_family_title", orientation="h",
                 color="yours", color_discrete_map={True: GOLD, False: TEAL}, hover_data={"programs": True, "yours": False},
                 labels={"odds": "strongest-tier odds", "cip_family_title": ""}, title="By field of study (top 10 feeder fields)")
    fig.update_layout(height=320, showlegend=False, xaxis_tickformat=".0%", margin=dict(l=0, r=10, t=40, b=0),
                      yaxis=dict(categoryorder="total ascending"))
    w2.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Each bar is the model's average probability for real programs with that credential or field that lead "
               "to this job. Gold marks your choice. Bars with fewer than 20 programs are hidden.")

    s = metrics
    hi = next(r for r in s["ai_outcomes"] if r["ai_exposure_category"] == "High AI Exposure")
    st.markdown(f"""<div class="stats">
      <div><b>{s['rows_clean']:,}</b><span>college programs analyzed</span></div>
      <div><b>{s['occupations']}</b><span>career paths ranked</span></div>
      <div><b>{hi['pct_strong']:.1f}%</b><span>of high-AI-exposure programs reach the strongest tier</span></div>
      <div><b>{s['held_out']['Random forest']['roc_auc']:.2f}</b><span>ROC-AUC on {s['split']['test_occupations']} occupations the model never saw</span></div>
    </div>""", unsafe_allow_html=True)


# =============================================================================
# 2. Explore the market
# =============================================================================
with tab2:
    st.markdown("### Explore all 132 career paths")
    c1, c2, c3, c4 = st.columns([1, 1.2, 1.2, 1.2])
    zones = c1.multiselect("Market zone", ["A", "B", "C"], default=["A", "B", "C"],
                           format_func=lambda z: core.ZONE_NAMES[z])
    ai_rng = c2.slider("AI exposure", 0.0, float(np.ceil(occ["ai_exposure"].max() * 10) / 10), (0.0, 1.0), 0.05)
    wage_min = c3.slider("Minimum median wage ($)", 0, int(occ["median_wage"].max()), 0, 5000)
    q = c4.text_input("Search occupations", "")
    view = occ[occ["zone"].isin(zones) & occ["ai_exposure"].between(*ai_rng) & (occ["median_wage"] >= wage_min)]
    if q:
        view = view[view[core.OCC_COL].str.contains(q, case=False)]
    st.caption(f"{len(view)} of {N} occupations match the filters.")

    if len(view):
        fig = px.scatter(view, x="projected_growth", y="median_wage", size="annual_openings", color="zone",
                         color_discrete_map=ZONE_COLORS, hover_name=core.OCC_COL, size_max=40,
                         hover_data={"rank": True, "ai_exposure": ":.2f", "zone": False, "annual_openings": ":.1f"},
                         labels={"projected_growth": "Projected growth 2024–34 (%)", "median_wage": "Median wage ($)",
                                 "zone": "Zone"})
        fig.update_layout(height=460, plot_bgcolor="white", margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=1.08))
        fig.update_xaxes(gridcolor="#e6ebf1", zeroline=True, zerolinecolor="#c3cbd6")
        fig.update_yaxes(gridcolor="#e6ebf1", tickprefix="$", tickformat=",")
        st.plotly_chart(fig, width="stretch")
        st.caption("Bubble size = annual openings. Hover for details; drag to zoom; double-click to reset.")
        table = view[["rank", core.OCC_COL, "zone", "ai_exposure", "median_wage", "projected_growth",
                      "annual_openings", "programs"]].rename(columns={
            core.OCC_COL: "occupation", "ai_exposure": "AI exposure", "median_wage": "median wage",
            "projected_growth": "growth %", "annual_openings": "openings (K/yr)"})
        st.dataframe(table, hide_index=True, width="stretch", height=360,
                     column_config={"median wage": st.column_config.NumberColumn(format="dollar"),
                                    "AI exposure": st.column_config.NumberColumn(format="%.2f"),
                                    "growth %": st.column_config.NumberColumn(format="%.2f")})
    else:
        st.info("No occupation matches these filters. Widen the AI-exposure range or lower the minimum wage.")

    st.markdown("### Does AI exposure mean weaker outcomes?")
    d1, d2 = st.columns(2)
    sel_c = d1.selectbox("Credential", ["All credentials"] + CREDS, key="ai_c")
    sel_f = d2.selectbox("Field of study", ["All fields"] + FIELDS, key="ai_f")
    t = tiers.copy()
    if sel_c != "All credentials":
        t = t[t["credential_name"] == sel_c]
    if sel_f != "All fields":
        t = t[t["cip_family_title"] == sel_f]
    if t["programs"].sum() >= 30:
        g = t.groupby(["ai_exposure_category", "career_outcome_category"])["programs"].sum().reset_index()
        g["share"] = g["programs"] / g.groupby("ai_exposure_category")["programs"].transform("sum")
        fig = px.bar(g, y="ai_exposure_category", x="share", color="career_outcome_category", orientation="h",
                     category_orders={"ai_exposure_category": core.AI_LABELS[::-1], "career_outcome_category": core.TIER_LABELS},
                     color_discrete_sequence=["#9ec5f4", "#5598e7", "#104281"], text_auto=".0%",
                     hover_data={"programs": True},
                     labels={"share": "share of programs", "ai_exposure_category": "", "career_outcome_category": ""})
        fig.update_layout(height=300, xaxis_tickformat=".0%", legend=dict(orientation="h", y=1.15),
                          margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{int(t['programs'].sum()):,} programs in this selection.")
    else:
        st.info("Fewer than 30 programs match this combination; choose a broader filter.")


# =============================================================================
# 3. Upload your data
# =============================================================================
def template_frame():
    return pd.DataFrame([
        {"program_name": "Example: B.A. Graphic Design", "cip_family_title": "Visual and Performing Arts",
         "credential_name": "Bachelor's Degree", "occupation_typical_entry_education": "Bachelor's degree",
         "institution_control": "Public", "ai_software_occupation_share": 0.07, "expert_system_occupation_share": 0.0,
         "ai_tools_max_per_occupation": 1, "hot_technologies_mean_per_occupation": 27.1, "linked_occupations_count": 6},
        {"program_name": "Example: B.S. Computer Science", "cip_family_title": "Computer and Information Sciences and Support Services",
         "credential_name": "Bachelor's Degree", "occupation_typical_entry_education": "Bachelor's degree",
         "institution_control": "Private nonprofit", "ai_software_occupation_share": 0.55, "expert_system_occupation_share": 0.1,
         "ai_tools_max_per_occupation": 3, "hot_technologies_mean_per_occupation": 90.0, "linked_occupations_count": 8},
    ])


with tab3:
    st.markdown("### Score your own dataset")
    st.markdown(
        "Upload a CSV of college programs. Two formats work:\n"
        "- **Raw format**: same columns as the Kaggle *College Majors 2026* file (or a newer release). The Phase 1 "
        "cleaning rules run first. If wage, growth and openings are present, PathRank also computes each program's "
        "actual career tier and **evaluates the model on your data**.\n"
        "- **Minimal format**: just the 9 model inputs (download the template). Programs are scored only.")
    t1, t2 = st.columns(2)
    t1.download_button("Download minimal template (CSV)", template_frame().to_csv(index=False).encode(),
                       "pathrank_template.csv", "text/csv")
    sample_path = os.path.join(HERE, "sample_data", "sample_programs_raw.csv")
    if os.path.exists(sample_path):
        t2.download_button("Download sample raw file (500 programs)", open(sample_path, "rb").read(),
                           "sample_programs_raw.csv", "text/csv")
    up = st.file_uploader("Upload a CSV", type=["csv"])
    use_sample = st.checkbox("Or try it with the sample raw file", value=False)

    data = None
    if up is not None:
        data = pd.read_csv(up, low_memory=False)
    elif use_sample and os.path.exists(sample_path):
        data = pd.read_csv(sample_path, low_memory=False)

    if data is not None:
        missing = core.missing_feature_columns(data)
        if missing:
            st.error("Your file is missing these model inputs: " + ", ".join(missing) +
                     ". Download the template to see the expected columns.")
        else:
            has_outcomes = all(col in data.columns for col in core.OUTCOME_COLUMNS)
            clean, log = core.clean(data, require_outcomes=False)
            with st.expander("Cleaning steps applied", expanded=False):
                st.table(pd.DataFrame(log, columns=["step", "rows"]))
            if clean.empty:
                st.warning("No rows were left after cleaning. Check that the numeric columns contain numbers.")
            else:
                clean["strong_probability"] = model.predict_proba(clean[core.FEATURES])[:, 1]
                clean["predicted_tier"] = np.where(clean["strong_probability"] >= 0.5, "Stronger", "Not stronger")
                if core.GROUP_COL in clean.columns:
                    clean = clean.merge(occ[[core.GROUP_COL, "rank", "zone"]], on=core.GROUP_COL, how="left")
                k1, k2, k3 = st.columns(3)
                k1.metric("Programs scored", f"{len(clean):,}")
                k2.metric("Average strongest-tier odds", f"{clean['strong_probability'].mean():.0%}")
                k3.metric("Predicted strong-tier programs", f"{(clean['predicted_tier'] == 'Stronger').mean():.0%}")

                if has_outcomes and clean[core.OUTCOME_COLUMNS].notna().all(axis=None):
                    ev = core.add_target(clean, ref)
                    rpt = core.classification_report_dict(ev["strong_career"].to_numpy(), ev["strong_probability"].to_numpy())
                    st.markdown("#### How well the model does on your file")
                    e1, e2, e3, e4, e5 = st.columns(5)
                    for col, (name, val) in zip([e1, e2, e3, e4, e5], rpt.items()):
                        col.metric(name.replace("_", " ").upper() if name == "roc_auc" else name.capitalize(),
                                   "n/a" if np.isnan(val) else f"{val:.3f}")
                    st.caption("Actual tiers use the training data's reference statistics, so they are comparable with the model. "
                               "If your file contains programs from the 2026 training data (like the sample file), these scores are "
                               "in-sample and optimistic; the honest held-out numbers are on the About the model tab.")
                    clean = ev

                g1, g2 = st.columns(2)
                fig = px.histogram(clean, x="strong_probability", nbins=20, color_discrete_sequence=[BLUE],
                                   labels={"strong_probability": "strongest-tier odds"})
                fig.update_layout(height=300, xaxis_tickformat=".0%", bargap=0.05, plot_bgcolor="white",
                                  margin=dict(l=0, r=0, t=10, b=0), yaxis_title="programs")
                g1.plotly_chart(fig, width="stretch")
                group_by = g2.selectbox("Break down by", ["credential_name", "cip_family_title", "institution_control",
                                                          "occupation_typical_entry_education"])
                br = clean.groupby(group_by)["strong_probability"].agg(["mean", "size"]).reset_index().sort_values("mean")
                fig = px.bar(br.tail(12), x="mean", y=group_by, orientation="h", color_discrete_sequence=[TEAL],
                             hover_data={"size": True}, labels={"mean": "average odds", group_by: ""})
                fig.update_layout(height=300, xaxis_tickformat=".0%", plot_bgcolor="white", margin=dict(l=0, r=0, t=10, b=0))
                g2.plotly_chart(fig, width="stretch")

                show_cols = [col for col in ["program_name", "institution_name", "cip_title", "credential_name",
                                             core.OCC_COL, "rank", "zone", "strong_probability", "predicted_tier",
                                             "career_outcome_category"] if col in clean.columns]
                st.dataframe(clean.sort_values("strong_probability", ascending=False)[show_cols].head(200),
                             hide_index=True, width="stretch",
                             column_config={"strong_probability": st.column_config.ProgressColumn(
                                 "strongest-tier odds", format="%.2f", min_value=0, max_value=1)})
                buf = io.StringIO()
                clean.to_csv(buf, index=False)
                st.download_button("Download scored file (CSV)", buf.getvalue().encode(), "pathrank_scored.csv", "text/csv")


# =============================================================================
# 4. About the model
# =============================================================================
with tab4:
    m = metrics
    st.markdown("### Which model PathRank uses, and how it was chosen")
    rp = m["rf_params"]
    st.markdown(
        f"PathRank uses the **random forest from Phase 2** (the best Phase 2 classifier), refit on all "
        f"{m['rows_clean']:,} cleaned programs: {rp['n_estimators']} trees, `min_samples_leaf={rp['min_samples_leaf']}`, "
        f"`max_features={rp['max_features']}`, `class_weight={rp['class_weight']}`. It predicts whether a program leads to "
        "the strongest third of career outcomes (wage, growth and openings combined) from 9 inputs that exclude the outcome "
        "variables themselves. K-means (k = 3) provides the market zones; logistic regression is kept as the baseline.")
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Held-out evaluation** ({m['split']['test_programs']:,} programs from "
                    f"{m['split']['test_occupations']} occupations never seen in training)")
        st.dataframe(pd.DataFrame(m["held_out"]).T.round(3), width="stretch")
        cm = np.array(m["rf_confusion_matrix"])
        fig = px.imshow(cm, text_auto=",d", color_continuous_scale="Blues",
                        x=["Predicted: not stronger", "Predicted: stronger"], y=["Actual: not stronger", "Actual: stronger"])
        fig.update_layout(height=300, coloraxis_showscale=False, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.markdown("**Top features (random forest importance)**")
        top = imp.head(10).iloc[::-1]
        fig = px.bar(top, x="importance", y="feature", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white", yaxis_title="")
        st.plotly_chart(fig, width="stretch")
    if m.get("cv_tuning"):
        st.markdown("**Tuning: 5-fold GroupKFold on the training occupations (ROC-AUC)**")
        cv = pd.DataFrame([{"model": r["model"], "settings": json.dumps(r["params"]) if r["params"] else "default",
                            "mean ROC-AUC": r["mean_auc"], "std": r["std_auc"]} for r in m["cv_tuning"]])
        st.dataframe(cv.round(4), hide_index=True, width="stretch")
    st.markdown("**Statistical tests: is AI exposure related to career outcomes?**")
    ts = m["tests"]
    st.dataframe(pd.DataFrame([
        {"test": "Chi-square: AI exposure group × outcome tier (programs)", "statistic": f"χ² = {ts['chi_square_ai_vs_tier']['chi2']:,.0f}, Cramér's V = {ts['chi_square_ai_vs_tier']['cramers_v']:.2f}", "p-value": f"{ts['chi_square_ai_vs_tier']['p_value']:.1e}"},
        {"test": "Kruskal–Wallis: wage across AI exposure groups (programs)", "statistic": f"H = {ts['kruskal_wallis_wage_by_ai_group']['H']:,.0f}", "p-value": f"{ts['kruskal_wallis_wage_by_ai_group']['p_value']:.1e}"},
        {"test": "Spearman: occupation AI exposure vs career score (132 occupations)", "statistic": f"ρ = {ts['spearman_occupation_ai_vs_career_score']['rho']:.3f}", "p-value": f"{ts['spearman_occupation_ai_vs_career_score']['p_value']:.1e}"},
        {"test": "Spearman: occupation AI exposure vs median wage (132 occupations)", "statistic": f"ρ = {ts['spearman_occupation_ai_vs_wage']['rho']:.3f}", "p-value": f"{ts['spearman_occupation_ai_vs_wage']['p_value']:.1e}"},
    ]), hide_index=True, width="stretch")
    st.caption("A p-value printed as 0.0e+00 is below the smallest number the computer can represent. With 218k programs, "
               "even tiny differences are significant, so the occupation-level Spearman tests (n = 132) are the more "
               "meaningful check.")
    mt = m.get("model_tests")
    if mt:
        st.markdown("**Is the model's skill real? (tests resample whole occupations)**")
        rows = [{"test": f"Permutation test: forest ROC-AUC vs shuffled labels ({mt['held_out_permutation_rf_auc']['n_occupations']} held-out occupations)",
                 "statistic": f"AUC = {mt['held_out_permutation_rf_auc']['auc']:.3f} (null 95th pct {mt['held_out_permutation_rf_auc']['null_95th']:.3f})",
                 "p-value": f"{mt['held_out_permutation_rf_auc']['p_value']:.4f}"}]
        if "cv_rf_vs_chance" in mt:
            rows += [{"test": "t-test: forest fold AUCs vs 0.5 (5 grouped folds)",
                      "statistic": f"t({mt['cv_rf_vs_chance']['df']}) = {mt['cv_rf_vs_chance']['t']:.2f}",
                      "p-value": f"{mt['cv_rf_vs_chance']['p_value']:.4f}"},
                     {"test": "Paired t-test: forest vs logistic fold AUCs",
                      "statistic": f"t({mt['cv_rf_vs_logistic_paired']['df']}) = {mt['cv_rf_vs_logistic_paired']['t']:.2f}",
                      "p-value": f"{mt['cv_rf_vs_logistic_paired']['p_value']:.3f}"}]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        b = mt["held_out_bootstrap_ci"]
        st.caption(f"Cluster bootstrap over held-out occupations ({b['n_boot']:,} resamples), 95% CIs: forest AUC "
                   f"{b['rf_auc_95ci'][0]:.3f}–{b['rf_auc_95ci'][1]:.3f}; logistic {b['lr_auc_95ci'][0]:.3f}–{b['lr_auc_95ci'][1]:.3f}; "
                   f"difference {b['rf_minus_lr_95ci'][0]:+.3f} to {b['rf_minus_lr_95ci'][1]:+.3f}.")

st.markdown("""<div class="foot"><b style="color:#fff">PathRank</b> · CSE 4/587 Data-Intensive Computing course project ·
Vikram Velankar, Shubham Mali, Shashank Ganivada · Data: College Majors 2026 (Kaggle).<br>
Student project at the University at Buffalo. Not an official University at Buffalo website or service.</div>""",
            unsafe_allow_html=True)
