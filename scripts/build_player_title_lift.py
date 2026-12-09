"""Use scikit-learn 1.9.0 to reproduce the frozen forest. Regenerate Team TEDDY's player replacement scenarios from the preseason SQLite snapshot."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "VETERAN_PLAYER_COUNT", "ROSTER_CONTINUITY", "TOP_5_HISTORICAL_MINUTE_SHARE",
    "TEAM_PROJECTED_RAPM_BLEND", "TEAM_PROJECTED_IMPACT", "PRIOR_CHAMPION",
    "PRIOR_W_PCT_PCTILE", "PRIOR_OFF_RATING_PCTILE", "PRIOR_DEF_RATING_PCTILE",
    "PRIOR_NET_RATING_PCTILE", "PRIOR_EFG_PCT_PCTILE", "PRIOR_PIE_PCTILE",
    "PRIOR_POINT_DIFF_PCTILE", "PRIOR_EXPECTED_WINS_PCTILE", "PRIOR_CLUTCH_NET_RATING_PCTILE",
    "PRIOR_TRANSITION_ORTG_PCTILE", "PRIOR_TRANSITION_DRTG_PCTILE",
    "PRIOR_CONTRACT_LOW_SALARY_DARKO_SURPLUS_WINS_PCTILE",
]


def title_probabilities(logistic, forest):
    ranks = np.array([rankdata(values) for values in (logistic, forest)])
    standardized = (ranks - ranks.mean(axis=1, keepdims=True)) / ranks.std(axis=1, keepdims=True)
    return 100 * softmax((0.7 * standardized[0] + 0.3 * standardized[1]) / 0.75)


def build(database):
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as db:
        def read(table):
            return pd.read_sql_query(f"SELECT * FROM {table}", db)

        historical = read("production_historical_model_features")
        current = read("production_preseason_current_features").set_index("TEAM_ABBREV")
        published = read("production_preseason_predictions").set_index("TEAM_ABBREV").loc[current.index]
        players = read("production_roster_player_projection").query("INCLUDED_IN_MODEL == 1").copy()
        coverage = read("teddy_team_fit_targets_v5_actionable").query("IS_CURRENT_ROSTER_PLAYER == 1")
        players = players.merge(
            coverage[["TARGET_TEAM_ABBREV", "NBA_ID", "ACTIONABLE_FIT_SCORE", "ACTIONABLE_FIT_ELIGIBLE",
                      "ACTIONABLE_FIT_PRIMARY_NEED"]],
            left_on=["CURRENT_TEAM_ABBREV", "NBA_ID"], right_on=["TARGET_TEAM_ABBREV", "NBA_ID"],
            how="left", validate="one_to_one",
        )
        assert players.ACTIONABLE_FIT_SCORE.notna().all()
    assert len(current) == 30 and historical.TARGET_SEASON.max() < current.TARGET_SEASON.min()
    assert players.NBA_ID.is_unique and np.allclose(current.PRODUCTION_REPLACEMENT_LEVEL, -0.9)

    historical = historical.sort_values(["TARGET_SEASON_START","TEAM_ABBREV"]).reset_index(drop=True)
    logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.2, solver="liblinear", class_weight="balanced",
                                                max_iter=5000, random_state=42))
    forest = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(n_estimators=1200, max_depth=4, min_samples_leaf=5,
                                                  class_weight="balanced_subsample", random_state=42, n_jobs=-1))
    for model in (logistic, forest):
        model.fit(historical[FEATURES], historical.CHAMPION.astype(int))
    logistic_base = logistic.predict_proba(current[FEATURES])[:, 1]
    forest_base = forest.predict_proba(current[FEATURES])[:, 1]
    forest_published = published.RANDOM_FOREST_PROBABILITY.to_numpy()
    np.testing.assert_allclose(logistic_base / logistic_base.sum(), published.LOGISTIC_PROBABILITY, atol=1e-9)
    np.testing.assert_allclose(forest_base / forest_base.sum(), forest_published, rtol=0, atol=1e-9)
    base = title_probabilities(logistic_base, forest_base)
    np.testing.assert_allclose(base, published.FINAL_MODEL_PROBABILITY_PCT, atol=1e-9)

    # Use the same missing-input convention as the stored team aggregates.
    w = players.STABILIZED_TEAM_WEIGHT
    rapm = players.RAPM_BLEND.fillna(0)
    darko = players.IMPACT_DARKO_DPM.fillna(0)
    group = players.CURRENT_TEAM_ABBREV
    unfilled = current.STABILIZED_UNFILLED_MINUTE_SHARE
    for signal, column in [(rapm, "TEAM_PROJECTED_RAPM_BLEND"), (darko, "TEAM_PROJECTED_DARKO_DPM")]:
        reconstructed = (signal * w).groupby(group).sum().reindex(current.index) - 0.9 * unfilled
        np.testing.assert_allclose(reconstructed, current[column], atol=1e-8)

    replaced = current.loc[group, FEATURES].reset_index(drop=True)
    rapm_loss = (w * (rapm + 0.9)).to_numpy()
    impact_loss = (w * (0.9 * rapm + 0.1 * darko + 0.9)).to_numpy()
    replaced["TEAM_PROJECTED_RAPM_BLEND"] -= rapm_loss
    replaced["TEAM_PROJECTED_IMPACT"] -= impact_loss
    logistic_alt = logistic.predict_proba(replaced)[:, 1]
    forest_alt = forest.predict_proba(replaced)[:, 1]
    results = {}
    for n, player in enumerate(players.itertuples()):
        team = player.CURRENT_TEAM_ABBREV
        i = current.index.get_loc(team)
        log = logistic_base.copy()
        log[i] = logistic_alt[n]
        rf = forest_base.copy()
        rf[i] = forest_alt[n]
        projected = title_probabilities(log, rf)
        fixed = title_probabilities(log, forest_published)
        np.testing.assert_allclose(projected.sum(), 100)
        lift = base[i] - projected[i]
        if player.STABILIZED_TEAM_WEIGHT == 0:
            np.testing.assert_allclose(lift, 0, atol=1e-9)
        results.setdefault(team, []).append({
            "player": player.PLAYER, "id": int(player.NBA_ID), "weight": round(player.STABILIZED_TEAM_WEIGHT, 6),
            "needFit": round(float(player.ACTIONABLE_FIT_SCORE), 6) if player.ACTIONABLE_FIT_ELIGIBLE else 0,
            "need": player.ACTIONABLE_FIT_PRIMARY_NEED if player.ACTIONABLE_FIT_ELIGIBLE else "",
            "impact": round(impact_loss[n], 6), "probability": round(projected[i], 6),
            "lift": round(lift, 6), "fixedForestLift": round(base[i] - fixed[i], 6),
            "rank": int(1 + np.sum(projected > projected[i] + 1e-10)),
        })
    for rows in results.values():
        rows.sort(key=lambda r: (-r["lift"], -r["impact"], r["player"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build(args.database)
    args.output.write_text("const playerTitleLift = " + json.dumps(result, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf-8")
