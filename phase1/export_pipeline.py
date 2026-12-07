"""Export the selected Phase 1 development refit without evaluating any rows."""

import ast
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import warnings

import joblib
import nbformat
import numpy as np
import pandas as pd
import requests
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


NOTEBOOK = Path("ANLY715_RAGTruth_Baseline.ipynb")
RESULTS = Path("results")
OUTPUT = Path("models/phase1")
MODEL = "full_l2_C1"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_notebook_functions(seed):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    by_id = {cell.id: cell.source for cell in notebook.cells}
    definitions = {
        "phase1-14": {"tokenize", "extract_numbers", "safe_divide", "extract_features"},
        "phase1-23": {"logistic_pipeline"},
    }
    namespace = {
        "re": re, "Pipeline": Pipeline, "StandardScaler": StandardScaler,
        "LogisticRegression": LogisticRegression, "RANDOM_SEED": seed,
    }
    provenance = {}
    for cell_id, expected in definitions.items():
        source = by_id[cell_id]
        nodes = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name in expected]
        if {node.name for node in nodes} != expected:
            raise ValueError(f"Missing required Phase 1 definitions in {cell_id}")
        provenance[cell_id] = hashlib.sha256(source.encode("utf-8")).hexdigest()
        code = compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec")
        exec(code, namespace)  # Evaluate only the named definitions in the repository notebook.
    return namespace, provenance


def verified_input(name, dataset):
    path = Path("data") / name
    expected = dataset["sha256"][name]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(dataset["base_url"] + name, timeout=120)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for downloaded {name}")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(response.content)
        temporary.replace(path)
    if sha256(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def jsonlines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def load_training_frame(metadata):
    dataset = metadata["dataset"]
    source_path = verified_input("source_info.jsonl", dataset)
    response_path = verified_input("response.jsonl", dataset)
    qa_contexts = {
        row["source_id"]: row["source_info"]["passages"]
        for row in jsonlines(source_path) if row["task_type"] == "QA"
    }
    rows = [
        {"response_id": row["id"], "source_id": row["source_id"],
         "target": int(bool(row["labels"])),
         "response": row["response"], "context": qa_contexts[row["source_id"]]}
        for row in jsonlines(response_path)
        if row["split"] == "train" and row["quality"] == "good" and row["source_id"] in qa_contexts
    ]
    records = pd.DataFrame(rows)
    oof_path = RESULTS / "oof_predictions.csv"
    keys = ["response_id", "source_id", "target"]
    expected = pd.read_csv(oof_path, usecols=keys, dtype={"response_id": str, "source_id": str})
    if len(expected) != len(records):
        raise ValueError("Phase 1 development cohort differs from the saved results")
    frame = expected.merge(records, on=keys, how="left", validate="one_to_one")
    cohort = metadata["cohort"]
    if (not frame[["response", "context"]].map(lambda text: isinstance(text, str)).all().all()
            or len(frame) != cohort["development_responses"]
            or frame["source_id"].nunique() != cohort["development_sources"]
            or int(frame["target"].sum()) != cohort["development_positives"]):
        raise ValueError("Development response IDs, groups or strict labels do not match the notebook")
    return frame


def verify_round_trip(original, reloaded, features):
    if type(original) is not type(reloaded) or tuple(reloaded.named_steps) != ("scaler", "classifier"):
        raise ValueError("Pipeline type or step order changed on reload")
    for option, value in original.get_params(deep=False).items():
        if option != "steps" and value != reloaded.get_params(deep=False)[option]:
            raise ValueError(f"Pipeline option changed on reload: {option}")
    for name in original.named_steps:
        before = original.named_steps[name]
        after = reloaded.named_steps[name]
        if type(before) is not type(after) or before.get_params() != after.get_params():
            raise ValueError(f"Step configuration changed on reload: {name}")
        before_state, after_state = vars(before), vars(after)
        if before_state.keys() != after_state.keys():
            raise ValueError(f"State fields changed on reload: {name}")
        for field, before_value in before_state.items():
            after_value = after_state[field]
            if isinstance(before_value, np.ndarray):
                np.testing.assert_array_equal(before_value, after_value, strict=True)
                if before_value.dtype.kind != "O" and before_value.tobytes() != after_value.tobytes():
                    raise ValueError(f"Numeric bytes changed on reload: {name}.{field}")
            elif before_value != after_value:
                raise ValueError(f"Fitted state changed on reload: {name}.{field}")

    np.testing.assert_array_equal(reloaded.feature_names_in_, features)
    np.testing.assert_array_equal(reloaded.classes_, [0, 1])
    scaler = reloaded.named_steps["scaler"]
    classifier = reloaded.named_steps["classifier"]
    # Feature order, scaler arrays, class order, weights and intercept together determine
    # the prediction function. Compare its exact state without scoring any response.
    return {
        "method": "Exact type, parameters and fitted-state equality before and after joblib reload",
        "rows_scored": 0,
        "scaler_state_sha1": joblib.hash(vars(scaler), hash_name="sha1"),
        "classifier_state_sha1": joblib.hash(vars(classifier), hash_name="sha1"),
    }


def main():
    metadata_path = RESULTS / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["primary_model"] != MODEL:
        raise ValueError("The saved Phase 1 model selection is not full_l2_C1")
    features = metadata["primary_features"]
    model_metrics = pd.read_csv(RESULTS / "model_metrics.csv").set_index("model")
    settings = model_metrics.loc[MODEL]
    if settings["family"] != "full" or bool(settings["uses_tfidf"]):
        raise ValueError("Unexpected statistical feature family")
    functions, code_hashes = load_notebook_functions(metadata["seed"])
    train = load_training_frame(metadata)
    design = train.apply(functions["extract_features"], axis=1, result_type="expand")
    if design.columns.tolist() != features or not np.isfinite(design.to_numpy()).all():
        raise ValueError("Unexpected statistical feature ordering or values")

    pipeline = functions["logistic_pipeline"](settings["penalty"], float(settings["C"]))
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(design, train["target"].to_numpy())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT / f"{MODEL}.joblib"
    temporary_model = model_path.with_suffix(".part")
    joblib.dump(pipeline, temporary_model, compress=3)
    verification = verify_round_trip(pipeline, joblib.load(temporary_model), features)
    record = {
        "model": MODEL,
        "model_sha256": sha256(temporary_model),
        "fit": "One refit on the official RAGTruth good-quality QA training cohort in Phase 1 order",
        "target": "At least one annotated hallucination span, including implicit_true",
        "features_in_order": features,
        "positive_class": 1,
        "configuration": {name: step.get_params() for name, step in pipeline.named_steps.items()},
        "dataset": metadata["dataset"],
        "cohort": metadata["cohort"],
        "seed": metadata["seed"],
        "phase1_oof_predictions_sha256": sha256(RESULTS / "oof_predictions.csv"),
        "phase1_run_metadata_sha256": sha256(metadata_path),
        "recipe": {"notebook": NOTEBOOK.as_posix(), "source_sha256_by_cell": code_hashes},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
        "reload_verification": verification,
        "evaluation_artifact": "results/oof_predictions.csv (grouped fold models)",
    }

    metadata_path = model_path.with_suffix(".json")
    temporary_metadata = metadata_path.with_suffix(".json.part")
    temporary_metadata.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_model.replace(model_path)
    temporary_metadata.replace(metadata_path)
    print(f"Saved {model_path} and verified identical fitted state after reload.")


if __name__ == "__main__":
    main()

