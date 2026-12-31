"""PathRank core logic, shared by train_model.py and app.py.

Project: AI Exposure and Career Outcomes Across U.S. College Programs (CSE 4/587, Phase 4)
Team:    Vikram Velankar, Shubham Mali, Shashank Ganivada

Contents
  1. Column definitions (same as Phases 1-3)
  2. Phase 1 cleaning rules, in pandas, for raw files and user uploads
  3. Career-outcome target (Phase 1 definition) with reusable reference statistics
  4. Model pipeline (Phase 2 random forest) and grouped evaluation helpers
  5. Product logic: occupation ranks, program profiles, a person's report and what-ifs
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# =============================================================================
# 1. Columns
# =============================================================================
KEEP_COLUMNS = [
    "program_id", "institution_name", "institution_control", "cip_code_4digit", "cip_title",
    "cip_family_title", "credential_level", "credential_name", "linked_occupations_count",
    "largest_linked_occupation", "largest_linked_occupation_soc", "occupation_typical_entry_education",
    "occupation_employment_2024_thousands", "occupation_growth_pct_2024_34",
    "occupation_annual_openings_thousands", "occupation_median_wage_2024_usd",
    "occupations_using_ai_software", "ai_software_occupation_share", "expert_system_occupation_share",
    "ai_tools_max_per_occupation", "hot_technologies_mean_per_occupation",
]
NUMERIC_COLUMNS = [
    "credential_level", "linked_occupations_count", "occupation_employment_2024_thousands",
    "occupation_growth_pct_2024_34", "occupation_annual_openings_thousands",
    "occupation_median_wage_2024_usd", "occupations_using_ai_software", "ai_software_occupation_share",
    "expert_system_occupation_share", "ai_tools_max_per_occupation", "hot_technologies_mean_per_occupation",
]
TEXT_COLUMNS = [
    "institution_name", "institution_control", "cip_title", "cip_family_title", "credential_name",
    "largest_linked_occupation", "occupation_typical_entry_education",
]
OUTCOME_COLUMNS = [
    "occupation_median_wage_2024_usd", "occupation_growth_pct_2024_34", "occupation_annual_openings_thousands",
]
CORE_COLUMNS = ["ai_software_occupation_share"] + OUTCOME_COLUMNS

NUMERIC_FEATURES = [
    "ai_software_occupation_share", "expert_system_occupation_share", "ai_tools_max_per_occupation",
    "hot_technologies_mean_per_occupation", "linked_occupations_count",
]
CATEGORICAL_FEATURES = [
    "cip_family_title", "credential_name", "occupation_typical_entry_education", "institution_control",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
GROUP_COL = "largest_linked_occupation_soc"
OCC_COL = "largest_linked_occupation"

AI_LABELS = ["No AI Exposure", "Low AI Exposure", "High AI Exposure"]
TIER_LABELS = ["Lower Career Outcomes", "Moderate Career Outcomes", "Stronger Career Outcomes"]
ZONE_NAMES = {"A": "Zone A: high-AI, high-opportunity", "B": "Zone B: high-volume hiring",
              "C": "Zone C: low-AI, lower-growth"}
CREDENTIAL_ORDER = [
    "Undergraduate Certificate or Diploma", "Associate's Degree", "Bachelor's Degree",
    "Post-baccalaureate Certificate", "Master's Degree", "Graduate/Professional Certificate",
    "Doctoral Degree", "First Professional Degree",
    "Non-Credential Program (Preparatory Coursework/Teacher Certification)",
]
SEED = 42


# =============================================================================
# 2. Phase 1 cleaning (pandas)
# =============================================================================
def clean(raw: pd.DataFrame, require_outcomes: bool = True) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Apply the Phase 1 rules. Returns the cleaned frame and a log of (step, rows).

    require_outcomes=False is used for uploads that only carry the model inputs:
    rows then need the 9 features, not wage/growth/openings.
    """
    log = [("rows received", len(raw))]
    cols = [c for c in KEEP_COLUMNS if c in raw.columns]
    df = raw[cols].copy()
    df = df.drop_duplicates()
    log.append(("after removing exact duplicates", len(df)))
    for c in NUMERIC_COLUMNS:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["program_id", "cip_code_4digit", GROUP_COL]:
        if c in df:
            df[c] = df[c].astype("string")
    for c in TEXT_COLUMNS:
        if c in df:
            df[c] = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    needed = CORE_COLUMNS if require_outcomes else ["ai_software_occupation_share"]
    needed = needed + [c for c in FEATURES if c in df.columns]
    df = df.dropna(subset=[c for c in needed if c in df.columns])
    log.append(("after dropping rows missing required values", len(df)))
    for c in ["ai_software_occupation_share", "expert_system_occupation_share"]:
        if c in df:
            df = df[(df[c] >= 0) & (df[c] <= 1)]
    for c in ["occupation_median_wage_2024_usd", "occupation_annual_openings_thousands"]:
        if c in df:
            df = df[df[c] >= 0]
    log.append(("after range checks", len(df)))
    df["ai_exposure_category"] = pd.cut(df["ai_software_occupation_share"], [-np.inf, 0, 0.20, np.inf],
                                        labels=AI_LABELS).astype("string")
    return df.reset_index(drop=True), log


def missing_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in FEATURES if c not in df.columns]


# =============================================================================
# 3. Career-outcome target
# =============================================================================
def target_reference(df: pd.DataFrame) -> dict:
    """Means, sample SDs and tertile cut points from the training dataset."""
    ref = {"mean": {}, "std": {}}
    for c in OUTCOME_COLUMNS:
        ref["mean"][c] = float(df[c].mean())
        ref["std"][c] = float(df[c].std())          # ddof=1, as in Phase 1
    score = career_score(df, ref)
    q1, q2 = score.quantile([1 / 3, 2 / 3])
    ref["cuts"] = [float(q1), float(q2)]
    return ref


def career_score(df: pd.DataFrame, ref: dict) -> pd.Series:
    z = [(df[c] - ref["mean"][c]) / ref["std"][c] for c in OUTCOME_COLUMNS]
    return sum(z) / len(z)


def add_target(df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    df = df.copy()
    df["career_outcome_score"] = career_score(df, ref)
    q1, q2 = ref["cuts"]
    df["career_outcome_category"] = np.select(
        [df["career_outcome_score"] <= q1, df["career_outcome_score"] <= q2], TIER_LABELS[:2], TIER_LABELS[2])
    df["strong_career"] = (df["career_outcome_category"] == TIER_LABELS[2]).astype(int)
    return df


# =============================================================================
# 4. Model
# =============================================================================
def make_rf(n_estimators=300, min_samples_leaf=5, max_features="sqrt", max_depth=None, seed=SEED):
    """Phase 2 random forest: one-hot categoricals, numeric passthrough, balanced class weights."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
                             remainder="passthrough")
    rf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                max_features=max_features, max_depth=max_depth,
                                class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    return Pipeline([("prep", prep), ("rf", rf)])


def make_logreg(seed=SEED):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC_FEATURES),
                              ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL_FEATURES)])
    return Pipeline([("prep", prep), ("lr", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                               random_state=seed))])


def grouped_split(df: pd.DataFrame, test_size=0.20, seed=SEED):
    """Phase 2 split: GroupShuffleSplit by occupation."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(df, df["strong_career"], df[GROUP_COL]))


def classification_report_dict(y, prob, threshold=0.5) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    pred = (prob >= threshold).astype(int)
    out = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)}
    out["roc_auc"] = roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan")
    return {k: float(v) for k, v in out.items()}


def feature_names(pipe) -> list[str]:
    names = pipe.named_steps["prep"].get_feature_names_out()
    return [n.replace("cat__", "").replace("remainder__", "") for n in names]


# =============================================================================
# 5. Product logic
# =============================================================================
def occupation_table(df: pd.DataFrame) -> pd.DataFrame:
    occ = (df.groupby([GROUP_COL, OCC_COL])
             .agg(ai_exposure=("ai_software_occupation_share", "mean"),
                  median_wage=("occupation_median_wage_2024_usd", "median"),
                  projected_growth=("occupation_growth_pct_2024_34", "median"),
                  annual_openings=("occupation_annual_openings_thousands", "median"),
                  hot_technologies=("hot_technologies_mean_per_occupation", "mean"),
                  average_career_score=("career_outcome_score", "mean"),
                  share_strong=("strong_career", "mean"),
                  programs=("program_id", "count"))
             .reset_index())
    occ = occ.sort_values(["average_career_score", GROUP_COL], ascending=[False, True]).reset_index(drop=True)
    occ["rank"] = np.arange(1, len(occ) + 1)
    occ["percentile"] = (len(occ) - occ["rank"] + 1) / len(occ) * 100
    return occ


def add_zones(occ: pd.DataFrame, k: int = 3, n_init: int = 50, seed: int = SEED):
    """K-means on standardized occupation figures (Phase 2), zones named by profile."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(occ[["ai_exposure", "median_wage", "projected_growth", "annual_openings"]])
    sil = {}
    for kk in range(2, 9):
        lab = KMeans(n_clusters=kk, n_init=n_init, random_state=seed).fit_predict(X)
        sil[kk] = float(silhouette_score(X, lab))
    labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)
    occ = occ.copy()
    occ["cluster"] = labels
    prof = occ.groupby("cluster").agg(ai=("ai_exposure", "mean"), op=("annual_openings", "median"))
    hi = prof["ai"].idxmax()
    vol = prof.drop(index=hi)["op"].idxmax()
    names = {hi: "A", vol: "B"}
    occ["zone"] = occ["cluster"].map(lambda c: names.get(c, "C"))
    return occ, sil


def program_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Distinct feature combinations per occupation with program counts.

    The product scores these profiles with the model, so a person's odds come
    from the model applied to the programs that match their choices.
    """
    keys = [GROUP_COL] + CATEGORICAL_FEATURES
    prof = (df.groupby(keys, dropna=False)
              .agg(programs=("program_id", "count"),
                   **{c: (c, "mean") for c in NUMERIC_FEATURES})
              .reset_index())
    return prof


def score_profiles(model, prof: pd.DataFrame) -> pd.DataFrame:
    prof = prof.copy()
    prof["strong_probability"] = model.predict_proba(prof[FEATURES])[:, 1]
    return prof


def weighted_odds(rows: pd.DataFrame):
    n = int(rows["programs"].sum())
    if n == 0:
        return None, 0
    return float(np.average(rows["strong_probability"], weights=rows["programs"])), n


def person_report(occ: pd.DataFrame, prof: pd.DataFrame, soc: str, field: str | None,
                  credential: str | None, min_programs: int = 20) -> dict:
    """Rank, verdict, odds and recommended changes for one person's choices."""
    p = occ.loc[occ[GROUP_COL] == soc].iloc[0]
    n_occ = len(occ)
    rows = prof[prof[GROUP_COL] == soc]

    def subset(f, c):
        r = rows
        if f:
            r = r[r["cip_family_title"] == f]
        if c:
            r = r[r["credential_name"] == c]
        return r

    basis = "your field and credential"
    odds, n = weighted_odds(subset(field, credential))
    if n < min_programs and credential:
        odds, n = weighted_odds(subset(field, None)); basis = "your field"
    if n < min_programs and field:
        odds, n = weighted_odds(subset(None, credential)); basis = "your credential (few programs in your field lead here)"
    if n < min_programs:
        odds, n = weighted_odds(rows); basis = "all programs that lead to this job"

    field_leads = bool(field) and subset(field, None)["programs"].sum() >= min_programs
    recs = []

    # what-if 1: credential
    cred_opts = []
    for c in CREDENTIAL_ORDER:
        o, k = weighted_odds(subset(field if field_leads else None, c))
        if k >= min_programs:
            cred_opts.append((c, o, k))
    if cred_opts:
        best = max(cred_opts, key=lambda t: t[1])
        if best[0] != credential and best[1] - odds >= 0.05:
            recs.append(("Credential", f"Aim for a {best[0]}",
                         f"Programs at this level that lead to this job reach the strongest tier "
                         f"{best[1]:.0%} of the time, versus {odds:.0%} for your current plan ({best[2]:,} programs)."))

    # what-if 2: field of study
    f_opts = []
    for f, g in rows.groupby("cip_family_title"):
        o, k = weighted_odds(g)
        if k >= min_programs and f != field and o - odds >= 0.05:
            f_opts.append((f, o, k))
    f_opts = sorted(f_opts, key=lambda t: -t[1])[:2]
    if f_opts:
        recs.append(("Field", "Consider " + " or ".join(t[0] for t in f_opts),
                     "Programs in " + ("these fields" if len(f_opts) > 1 else "this field") +
                     " that lead to this job show " + " and ".join(f"{t[1]:.0%}" for t in f_opts) +
                     " strongest-tier odds."))
    elif field and not field_leads:
        recs.append(("Field", "Your field rarely leads to this job",
                     f"Fewer than {min_programs} programs in {field} lead here; the odds above use other programs that do."))

    # what-if 3: in-demand technology skills
    top_hot = occ.loc[occ["rank"] <= round(n_occ / 3), "hot_technologies"].mean()
    if p["hot_technologies"] < top_hot - 0.3:
        recs.append(("Skills", "Build in-demand technical tools",
                     f"The top third of ranked jobs use about {top_hot:.1f} in-demand technologies; this job uses "
                     f"{p['hot_technologies']:.1f}. Technology use was the strongest predictor in our models."))
    else:
        recs.append(("Skills", "Keep your tool skills current",
                     f"This job already uses about {p['hot_technologies']:.1f} in-demand technologies "
                     f"(top-third average {top_hot:.1f}). Staying fluent in them is the clearest lever in the data."))

    # what-if 4: related jobs that rank higher
    if field:
        feeders = [field]
    else:
        feeders = list(rows.groupby("cip_family_title")["programs"].sum().sort_values(ascending=False).index[:2])
    reach = prof[prof["cip_family_title"].isin(feeders)].groupby(GROUP_COL)["programs"].sum()
    near = (occ[occ[GROUP_COL].isin(reach[reach >= min_programs].index) & (occ["rank"] < p["rank"])]
              .assign(reach=lambda d: d[GROUP_COL].map(reach))
              .sort_values(["reach", "rank"], ascending=[False, True]).head(3))
    if len(near):
        recs.append(("Related jobs", "Look at related jobs that rank higher",
                     f"Reachable from {' or '.join(feeders)}: " +
                     "; ".join(f"#{r['rank']} {r[OCC_COL]} (${r['median_wage']:,.0f}, {r['projected_growth']:+.2f}% growth)"
                               for _, r in near.iterrows()) + "."))

    third = n_occ / 3
    if p["rank"] <= third:
        verdict = ("good", "Strong choice", "This job sits in the top third of the market on pay, growth and openings.")
    elif p["rank"] <= 2 * third:
        verdict = ("ok", "Reasonable choice, with trade-offs", "This job is mid-ranked. The changes below are linked to stronger outcomes.")
    else:
        verdict = ("weak", "Weaker market: plan around it", "This job ranks in the bottom third on pay, growth and openings. The changes below can improve your odds.")
    if p["ai_exposure"] > 0.20:
        verdict = (verdict[0], verdict[1], verdict[2] + " It is highly exposed to AI; in our data most highly exposed jobs still landed in the strongest tier.")

    return {"occupation": p, "n_occupations": n_occ, "odds": odds, "odds_programs": n, "basis": basis,
            "recommendations": recs, "verdict": verdict}


def ordinal(n: float) -> str:
    k = int(round(n))
    if 11 <= k % 100 <= 13:
        return f"{k}th"
    return f"{k}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th') }"


def safe_ceil(x: float) -> int:
    return int(math.ceil(x))
