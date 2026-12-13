"""Verify ANLY715 supplementary diagnostics from freshly hash-pinned raw files.

Run in the isolated audit directory with --repo pointing to the read-only public checkout.
Only the good-quality QA development cohort is materialized. No detector is persisted.
"""
import argparse
import ast
import hashlib
import json
import platform
import re
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonlines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def extract_original_definitions(notebook, pins, seed):
    cells = {cell["id"]: "".join(cell["source"]) for cell in json.loads(notebook.read_bytes())["cells"]}
    namespace = dict(re=re, Pipeline=Pipeline,
                     LogisticRegression=LogisticRegression, StandardScaler=StandardScaler,
                     RANDOM_SEED=seed)
    recipes = {"phase1-14": {"tokenize", "extract_numbers", "safe_divide", "extract_features"},
               "phase1-23": {"logistic_pipeline"}}
    for cell, selection in recipes.items():
        source = cells[cell]
        assert hashlib.sha256(source.encode()).hexdigest() == pins[cell]
        defs = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                and node.name in selection]
        assert {node.name for node in defs} == selection
        exec(compile(ast.Module(body=defs, type_ignores=[]), str(notebook), "exec"), namespace)
    return namespace


def summarize_bins(features, target):
    bins = []
    for name in features:
        x = features[name]
        edges = np.unique(np.quantile(x.to_numpy(), np.linspace(0, 1, 11)))
        labels = np.searchsorted(edges[1:-1], x, side="left")
        for i in range(len(edges) - 1):
            keep = labels == i
            total = int(keep.sum())
            if total == 0:
                continue
            positive = int(target[keep].sum())
            bins.append(dict(feature=name, bin=i+1, lower=edges[i], upper=edges[i+1],
                             n=total, positives=positive, negatives=total-positive,
                             mean_feature=x[keep].mean(),
                             marginal_log_odds=np.log((positive+.5)/(total-positive+.5))))
    return pd.DataFrame(bins)


def run(args):
    repo, root = args.repo.resolve(), args.audit.resolve()
    dest = root / "verified"
    meta_path = repo / "results/run_metadata.json"
    archive_path = repo / "results/oof_predictions.csv"
    pinned_model = json.loads((repo / "models/phase1/full_l2_C1.json").read_bytes())
    assert checksum(meta_path) == pinned_model["phase1_run_metadata_sha256"]
    assert checksum(archive_path) == pinned_model["phase1_oof_predictions_sha256"]
    metadata = json.loads(meta_path.read_bytes())
    assert metadata["dataset"] == pinned_model["dataset"]
    names = metadata["primary_features"]
    assert names == pinned_model["features_in_order"]
    for name, expected in metadata["dataset"]["sha256"].items():
        assert checksum(root / "data" / name) == expected
    funcs = extract_original_definitions(repo / pinned_model["recipe"]["notebook"],
                                         pinned_model["recipe"]["source_sha256_by_cell"], metadata["seed"])
    baseline_model = metadata["primary_model"]
    archive = pd.read_csv(archive_path, usecols=["response_id","source_id","target","fold",baseline_model],
                          dtype={"response_id": str, "source_id": str}, float_precision="round_trip")
    assert archive["response_id"].is_unique and archive["response_id"].notna().all()
    assert archive["source_id"].notna().all() and set(archive["fold"]) == set(range(1,6))
    assert archive.groupby("source_id")["fold"].nunique().eq(1).all()
    contexts = {}
    for source in jsonlines(root / "data/source_info.jsonl"):
        if source["task_type"] == "QA":
            sid = str(source["source_id"])
            assert sid not in contexts
            contexts[sid] = source["source_info"]["passages"]
    responses = {}
    for row in jsonlines(root / "data/response.jsonl"):
        if row["split"] != "train" or row["quality"] != "good":
            continue
        sid = str(row["source_id"])
        if sid not in contexts:
            continue
        rid = str(row["id"])
        assert rid not in responses and isinstance(row["labels"], list)
        assert isinstance(row["response"], str) and isinstance(contexts[sid], str)
        responses[rid] = (sid, int(bool(row["labels"])), row["response"])
    assert set(responses) == set(archive["response_id"])
    reconstructed_keys = [(responses[r][0], responses[r][1]) for r in archive["response_id"]]
    assert reconstructed_keys == list(zip(archive["source_id"], archive["target"]))
    features = pd.DataFrame([funcs["extract_features"]({"response": responses[rid][2], "context": contexts[sid]})
                             for rid, sid in zip(archive["response_id"], archive["source_id"])])
    y = archive["target"].to_numpy()
    g = archive["source_id"].to_numpy()
    assert features.columns.tolist() == names and np.isfinite(features.to_numpy()).all()
    assert (len(y), int(y.sum()), int((y == 0).sum()), len(set(g))) == (4892,1546,3346,839)
    a, b = features[y == 1], features[y == 0]
    desc = pd.DataFrame(dict(halluc_mean=a.mean(), halluc_sd=a.std(ddof=1),
                             supported_mean=b.mean(), supported_sd=b.std(ddof=1),
                             SMD=(a.mean()-b.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)))
    spread = features.std(ddof=0)
    constant = spread.index[spread == 0].tolist()
    assert not constant, f"Constant predictors cannot have ordinary VIFs: {constant}"
    z = ((features-features.mean())/spread).to_numpy()
    sv = np.linalg.svd(z, compute_uv=False)
    rank = int(np.linalg.matrix_rank(z))
    augmented_rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(z)), z])))
    vifs = {}
    r2s = {}
    for j, f in enumerate(names):
        target = z[:, j]
        predictors = np.delete(z, j, axis=1)
        fit = LinearRegression(fit_intercept=True).fit(predictors, target)
        resid = target-fit.predict(predictors)
        fraction = float(resid @ resid / ((target-target.mean()) @ (target-target.mean())))
        r2s[f] = 1-fraction
        vifs[f] = 1/fraction if fraction > np.finfo(float).eps else np.inf
    desc["VIF"] = pd.Series(vifs)
    desc.index.name = "feature"
    supplied = pd.read_csv(root / "supplied/descriptives_vif.csv", index_col=0)
    assert supplied.index.tolist() == desc.index.tolist() and supplied.columns.tolist() == desc.columns.tolist()
    comparison = pd.concat({"supplied": supplied, "verified": desc, "difference": desc-supplied}, axis=1)
    comparison.columns = ["_".join(col) for col in comparison.columns]
    comparison["all_columns_match_at_4dp"] = (desc.round(4)-supplied).abs().le(1e-10).all(axis=1)
    comparison.index.name = "feature"
    comparison["auxiliary_R2"] = pd.Series(r2s)
    comparison.to_csv(dest / "predictor_comparison.csv")
    corr = features.corr()
    corr.to_csv(dest / "predictor_correlations.csv")
    bins = summarize_bins(features, y)
    bins.to_csv(dest / "marginal_log_odds_bins.csv", index=False)

    archived_fold = archive["fold"].to_numpy()
    regenerated = np.zeros(len(y), dtype=int)
    for number, (_, valid) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                                        .split(features, y, g), 1):
        regenerated[valid] = number
    assert np.array_equal(regenerated, archived_fold)
    scores = {key: np.full(len(y), np.nan) for key in ("baseline_refit", "reviewer_linear_refit", "spline")}
    fold_details = []
    for fold in range(1, 6):
        tr, va = archived_fold != fold, archived_fold == fold
        assert not set(g[tr]) & set(g[va])
        xf, xv, yf = features.loc[tr], features.loc[va], y[tr]
        models = {
            "baseline_refit": funcs["logistic_pipeline"]("l2", 1.0),
            "reviewer_linear_refit": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=42)),
            "spline": make_pipeline(SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False),
                                    StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=42)),
        }
        detail = dict(fold=fold, training_n=int(tr.sum()), validation_n=int(va.sum()),
                      validation_positives=int(y[va].sum()), validation_groups=len(set(g[va])))
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            for key, model in models.items():
                model.fit(xf, yf)
                scores[key][va] = model.predict_proba(xv)[:, 1]
                detail[key+"_iterations"] = int(model.steps[-1][1].n_iter_.max())
                detail[key+"_AP"] = float(average_precision_score(y[va], scores[key][va]))
                detail[key+"_AUROC"] = float(roc_auc_score(y[va], scores[key][va]))
        spline = models["spline"].named_steps["splinetransformer"]
        basis_train = spline.transform(xf)
        assert basis_train.shape[1] == 50
        np.testing.assert_allclose(models["spline"].named_steps["standardscaler"].mean_, basis_train.mean(axis=0))
        np.testing.assert_allclose(models["baseline_refit"].named_steps["scaler"].mean_, xf.mean(axis=0))
        detail["spline_basis_columns"] = basis_train.shape[1]
        detail["spline_basis_centered_rank"] = int(np.linalg.matrix_rank(basis_train - basis_train.mean(axis=0)))
        detail["spline_constant_basis_columns"] = spline.get_feature_names_out()[np.ptp(basis_train, axis=0) == 0].tolist()
        detail["quantile_knots_with_repetitions"] = {}
        for feature, fitted in zip(names, spline.bsplines_):
            knots = fitted.t[3:-3]
            reference = np.percentile(xf[feature], [0, 100/3, 200/3, 100])
            np.testing.assert_allclose(knots, reference)
            if len(np.unique(knots)) < len(knots):
                detail["quantile_knots_with_repetitions"][feature] = knots.tolist()
        fold_details.append(detail)
    saved = archive[baseline_model].to_numpy()
    for prediction in scores.values():
        assert np.isfinite(prediction).all()
    pred = archive[["response_id", "source_id", "fold", "target"]].assign(archived=saved, **scores)
    pred.to_csv(dest / "development_oof_check.csv", index=False)
    metrics = {name: dict(ap=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y,p)))
               for name,p in {"archived":saved, **scores}.items()}
    metrics["baseline_minus_saved_absolute_score_max"] = float(np.max(np.abs(scores["baseline_refit"]-saved)))
    metrics["reviewer_linear_minus_baseline_absolute_score_max"] = float(np.max(np.abs(scores["reviewer_linear_refit"]-scores["baseline_refit"])))
    metrics["spline_minus_linear"] = {m: metrics["spline"][m]-metrics["baseline_refit"][m] for m in ("ap","auroc")}
    assert np.allclose(scores["baseline_refit"], saved, atol=1e-8, rtol=1e-8)
    pairs = [(left,right,float(corr.loc[left,right])) for j,left in enumerate(names) for right in names[j+1:]]
    pairs.sort(key=lambda row: -abs(row[2]))
    rpt = dict(cohort=dict(total=len(y), positives=int(y.sum()), negatives=int((y==0).sum()),
                          source_groups=len(set(g)), response_ids_unique=True,
                          exact_archive_id_source_label_match=True),
               predictor_rank=rank, intercept_augmented_rank=augmented_rank, constant_predictors=constant,
               standardized_singular_values=sv.tolist(), standardized_condition_number=float(sv[0]/sv[-1]),
               upper_absolute_predictor_correlations=pairs[:5],
               supplied_descriptives_and_vifs_match_at_4dp=bool(comparison["all_columns_match_at_4dp"].all()),
               bin_counts=bins.groupby("feature").size().to_dict(), fold_details=fold_details,
               regenerated_assignments_match_archive=True, pooled_oof_metrics=metrics,
               repository_commit=args.commit, python=platform.python_version(),
               packages={name:version(name) for name in ("numpy","pandas","scipy","scikit-learn","threadpoolctl")},
               metadata_sha256=checksum(meta_path), archived_oof_sha256=checksum(archive_path))
    (dest / "verification.json").write_text(json.dumps(rpt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in rpt.items() if k!="fold_details"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    run(parser.parse_args())
