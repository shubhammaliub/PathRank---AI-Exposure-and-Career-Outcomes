"""Build every artifact the PathRank app needs, from a raw dataset.

Usage
  python train_model.py                                  # default data/college_majors_2026.csv
  python train_model.py --data path/to/other_release.csv # any file with the same columns
  python train_model.py --tune                           # also re-run the grouped-CV tuning grid

Steps
  1. Clean the raw file with the Phase 1 rules (pathrank_core.clean).
  2. Build the career-outcome target and save its reference statistics.
  3. Statistical tests of AI exposure vs career outcomes (chi-square, Kruskal-Wallis, Spearman).
  4. Phase 2 grouped split (20% of occupations held out, random_state=42).
  5. Optional: tune the random forest with 5-fold GroupKFold on the training occupations.
  6. Evaluate the chosen random forest and a logistic-regression baseline on the held-out occupations,
     with significance tests (occupation-level permutation test, cluster bootstrap CIs, paired fold t-tests).
  7. Refit the random forest on all data; rank occupations, assign k-means zones, score program profiles.
  8. Write artifacts/ (model.joblib, occupations.csv, profiles.csv, metrics.json, reference.json).
"""
import argparse
import datetime as dt
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

import pathrank_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
# Best setting from the grouped-CV grid (python train_model.py --tune reproduces it).
DEFAULT_PARAMS = {"min_samples_leaf": 5, "max_features": "sqrt"}
GRID = [{"min_samples_leaf": l, "max_features": m} for l in (1, 5, 20) for m in ("sqrt", 0.5)]


def stats_tests(df: pd.DataFrame, occ: pd.DataFrame) -> dict:
    from scipy import stats
    ct = pd.crosstab(df["ai_exposure_category"], df["career_outcome_category"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
    groups = [df.loc[df["ai_exposure_category"] == g, "occupation_median_wage_2024_usd"] for g in core.AI_LABELS]
    kw, p_kw = stats.kruskal(*groups)
    rho, p_rho = stats.spearmanr(occ["ai_exposure"], occ["average_career_score"])
    rho_w, p_rho_w = stats.spearmanr(occ["ai_exposure"], occ["median_wage"])
    return {
        "chi_square_ai_vs_tier": {"chi2": float(chi2), "dof": int(dof), "p_value": float(p_chi), "cramers_v": cramers_v,
                                  "n_programs": int(n)},
        "kruskal_wallis_wage_by_ai_group": {"H": float(kw), "p_value": float(p_kw)},
        "spearman_occupation_ai_vs_career_score": {"rho": float(rho), "p_value": float(p_rho), "n_occupations": len(occ)},
        "spearman_occupation_ai_vs_wage": {"rho": float(rho_w), "p_value": float(p_rho_w), "n_occupations": len(occ)},
    }


def model_tests(test: pd.DataFrame, p_rf: np.ndarray, p_lr: np.ndarray, cv_rows, n_perm: int = 5000,
                n_boot: int = 2000, seed: int = 0) -> dict:
    """Significance tests for the model evaluation.

    Programs that share an occupation share its outcome, so programs are not independent.
    The tests therefore resample or permute whole occupations, not programs.
      - permutation test: shuffle the outcome labels across the held-out occupations and
        recompute the forest's ROC-AUC; p = share of shuffles that score at least as well.
      - cluster bootstrap: resample held-out occupations with replacement for 95% CIs of the
        AUCs and of the forest-minus-logistic AUC difference.
      - fold tests (needs cv_tuning): one-sample t-test of the chosen forest's fold AUCs
        against 0.5 (chance), and a paired t-test of forest vs logistic regression fold AUCs.
    """
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y = test["strong_career"].to_numpy()
    occ_codes, occ_idx = np.unique(test[core.GROUP_COL].to_numpy(), return_inverse=True)
    y_occ = pd.Series(y).groupby(occ_idx).max().to_numpy()      # label is constant within an occupation
    obs = roc_auc_score(y, p_rf)
    perm = np.array([roc_auc_score(rng.permutation(y_occ)[occ_idx], p_rf) for _ in range(n_perm)])
    p_perm = (np.sum(perm >= obs) + 1) / (n_perm + 1)

    members = [np.flatnonzero(occ_idx == k) for k in range(len(occ_codes))]
    boot_rf, boot_lr = [], []
    while len(boot_rf) < n_boot:
        pick = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if y[pick].min() == y[pick].max():
            continue
        boot_rf.append(roc_auc_score(y[pick], p_rf[pick]))
        boot_lr.append(roc_auc_score(y[pick], p_lr[pick]))
    boot_rf, boot_lr = np.array(boot_rf), np.array(boot_lr)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {"held_out_permutation_rf_auc": {"auc": float(obs), "null_mean": float(perm.mean()),
                                           "null_95th": float(np.percentile(perm, 95)), "n_permutations": n_perm,
                                           "p_value": float(p_perm), "n_occupations": int(len(occ_codes))},
           "held_out_bootstrap_ci": {"rf_auc_95ci": ci(boot_rf), "lr_auc_95ci": ci(boot_lr),
                                     "rf_minus_lr_95ci": ci(boot_rf - boot_lr),
                                     "share_rf_better": float(np.mean(boot_rf > boot_lr)), "n_boot": n_boot}}
    if cv_rows:
        rf_row = max((r for r in cv_rows if r["model"] == "Random forest"), key=lambda r: r["mean_auc"])
        lr_row = next(r for r in cv_rows if r["model"] == "Logistic regression")
        a, b = np.array(rf_row["fold_auc"]), np.array(lr_row["fold_auc"])
        t1, p1 = stats.ttest_1samp(a, 0.5)
        t2, p2 = stats.ttest_rel(a, b)
        out["cv_rf_vs_chance"] = {"t": float(t1), "df": len(a) - 1, "p_value": float(p1), "mean_auc": float(a.mean())}
        out["cv_rf_vs_logistic_paired"] = {"t": float(t2), "df": len(a) - 1, "p_value": float(p2),
                                           "mean_difference": float((a - b).mean())}
    return out


def tune(train: pd.DataFrame, folds: int, n_trees: int) -> list[dict]:
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    X, y, g = train[core.FEATURES], train["strong_career"].to_numpy(), train[core.GROUP_COL]
    splits = list(GroupKFold(n_splits=folds).split(X, y, g))
    rows = []
    candidates = [("Random forest", p) for p in GRID] + [("Logistic regression", None)]
    for name, params in candidates:
        aucs, t = [], time.time()
        for tr, va in splits:
            m = core.make_rf(n_estimators=n_trees, **params) if params else core.make_logreg()
            m.fit(X.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        rows.append({"model": name, "params": params, "fold_auc": [float(a) for a in aucs],
                     "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs)), "seconds": round(time.time() - t, 1)})
        print(f"  {name:20s} {str(params or 'default'):42s} AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "college_majors_2026.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "artifacts"))
    ap.add_argument("--tune", action="store_true", help="run the grouped-CV tuning grid (about 10-15 min)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trees", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    print(f"[1/7] Cleaning {args.data}")
    raw = pd.read_csv(args.data, low_memory=False)
    df, log = core.clean(raw, require_outcomes=True)
    for step, rows in log:
        print(f"      {step:45s} {rows:>9,}")

    print("[2/7] Building the career-outcome target")
    ref = core.target_reference(df)
    df = core.add_target(df, ref)

    print("[3/7] Occupation table, statistical tests")
    occ = core.occupation_table(df)
    tests = stats_tests(df, occ)
    for k, v in tests.items():
        print(f"      {k}: p = {v['p_value']:.3g}")

    print("[4/7] Grouped train/test split (20% of occupations held out)")
    tr_idx, te_idx = core.grouped_split(df)
    train, test = df.iloc[tr_idx], df.iloc[te_idx]
    split_info = {"train_programs": len(train), "test_programs": len(test),
                  "train_occupations": int(train[core.GROUP_COL].nunique()),
                  "test_occupations": int(test[core.GROUP_COL].nunique()),
                  "train_pct_strong": float(train["strong_career"].mean() * 100),
                  "test_pct_strong": float(test["strong_career"].mean() * 100)}
    print("      ", split_info)

    cv_rows, params = None, dict(DEFAULT_PARAMS)
    if args.tune:
        print(f"[5/7] Tuning with {args.folds}-fold GroupKFold on the training occupations")
        cv_rows = tune(train, args.folds, n_trees=150)
        best = max((r for r in cv_rows if r["model"] == "Random forest"), key=lambda r: r["mean_auc"])
        params = best["params"]
        print("      best:", params)
    else:
        print(f"[5/7] Skipping tuning; using {params} (run with --tune to redo the grid)")
        old = os.path.join(args.out, "metrics.json")
        if os.path.exists(old):
            cv_rows = json.load(open(old)).get("cv_tuning")

    print("[6/7] Held-out evaluation")
    t = time.time()
    rf = core.make_rf(n_estimators=args.trees, **params).fit(train[core.FEATURES], train["strong_career"])
    rf_time = time.time() - t
    lr = core.make_logreg().fit(train[core.FEATURES], train["strong_career"])
    yte = test["strong_career"].to_numpy()
    held = {"Random forest": core.classification_report_dict(yte, rf.predict_proba(test[core.FEATURES])[:, 1]),
            "Logistic regression": core.classification_report_dict(yte, lr.predict_proba(test[core.FEATURES])[:, 1])}
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yte, (rf.predict_proba(test[core.FEATURES])[:, 1] >= 0.5).astype(int)).tolist()
    for k, v in held.items():
        print(f"      {k:20s} " + "  ".join(f"{m} {x:.3f}" for m, x in v.items()))
    mtests = model_tests(test, rf.predict_proba(test[core.FEATURES])[:, 1],
                         lr.predict_proba(test[core.FEATURES])[:, 1], cv_rows)
    for k, v in mtests.items():
        print(f"      {k}: " + (f"p = {v['p_value']:.3g}" if "p_value" in v else str(v)))

    print("[7/7] Final model on all data, zones, profiles")
    final = core.make_rf(n_estimators=args.trees, **params).fit(df[core.FEATURES], df["strong_career"])
    occ, sil = core.add_zones(occ, k=3)
    prof = core.score_profiles(final, core.program_profiles(df))
    imp = (pd.DataFrame({"feature": core.feature_names(final),
                         "importance": final.named_steps["rf"].feature_importances_})
             .sort_values("importance", ascending=False))

    joblib.dump(final, os.path.join(args.out, "model.joblib"), compress=3)
    occ.to_csv(os.path.join(args.out, "occupations.csv"), index=False)
    prof.to_csv(os.path.join(args.out, "profiles.csv"), index=False)
    imp.to_csv(os.path.join(args.out, "feature_importance.csv"), index=False)
    json.dump(ref, open(os.path.join(args.out, "reference.json"), "w"), indent=2)
    (df.groupby(["ai_exposure_category", "career_outcome_category", "credential_name", "cip_family_title"])
       .size().rename("programs").reset_index()
       .to_csv(os.path.join(args.out, "ai_tiers.csv"), index=False))
    ai_out = (df.groupby("ai_exposure_category")
                .agg(programs=("program_id", "count"), median_wage=("occupation_median_wage_2024_usd", "median"),
                     median_growth=("occupation_growth_pct_2024_34", "median"),
                     median_openings=("occupation_annual_openings_thousands", "median"),
                     pct_strong=("strong_career", lambda s: s.mean() * 100))
                .reindex(core.AI_LABELS).reset_index())
    metrics = {
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_file": os.path.basename(args.data),
        "cleaning_log": log, "rows_clean": len(df), "occupations": len(occ),
        "split": split_info, "rf_params": {"n_estimators": args.trees, **params, "class_weight": "balanced_subsample"},
        "held_out": held, "rf_confusion_matrix": cm, "rf_train_seconds": round(rf_time, 1),
        "cv_tuning": cv_rows, "kmeans_silhouette": sil,
        "zone_sizes": occ["zone"].value_counts().sort_index().to_dict(),
        "tests": tests, "model_tests": mtests, "ai_outcomes": ai_out.to_dict(orient="records"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2, default=float)
    print(f"Done in {metrics['runtime_seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()
