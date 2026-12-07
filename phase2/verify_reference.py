"""Numerical parity against the pinned upstream nli_sp and model forward methods."""

import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass
from logging import warning
from time import perf_counter
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np
import torch
from nltk.tokenize import sent_tokenize
from torch import nn
from tqdm import tqdm
from transformers.models.roberta.modeling_roberta import RobertaLMHead, RobertaModel

from phase2.alignscore_base import ASSET_ROOT, CHECKPOINT_NAME, MODE, PAIR_BATCH, AlignScorer, setup_assets
from phase2.run_alignscore import RESULTS, SEED, load_development, setup_device, write_json


def reference_methods():
    upstream = ASSET_ROOT / "upstream"
    inference_file = upstream / "inference.py"
    model_file = upstream / "model.py"
    inference_tree = ast.parse(inference_file.read_text(encoding="utf-8"))
    model_tree = ast.parse(model_file.read_text(encoding="utf-8"))
    inference = next(node for node in inference_tree.body if isinstance(node, ast.ClassDef) and node.name == "Inferencer")
    model = next(node for node in model_tree.body if isinstance(node, ast.ClassDef) and node.name == "BERTAlignModel")
    forward = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    output = next(node for node in model_tree.body if isinstance(node, ast.ClassDef) and node.name == "ModelOutput")

    # Compile just the official inference class and the forward method/output dataclass.
    # The Lightning training framework and spaCy initializer are outside the verified scoring path.
    reference_namespace = {
        "__name__": __name__, "torch": torch, "nn": nn, "sent_tokenize": sent_tokenize,
        "tqdm": tqdm, "warning": warning, "dataclass": dataclass, "Optional": Optional, "Tuple": Tuple,
    }
    exec(compile(ast.Module(body=[inference], type_ignores=[]), str(inference_file), "exec"), reference_namespace)
    exec(compile(ast.Module(body=[output, forward], type_ignores=[]), str(model_file), "exec"), reference_namespace)
    return reference_namespace["Inferencer"], reference_namespace["forward"]


def original_forward_wrapper(scorer, forward):
    config = deepcopy(scorer.model.base_model.config)
    config._attn_implementation = 'eager'
    with torch.device("meta"):
        legacy_backbone = RobertaModel(config)
        auxiliary_heads = {
            "mlm_head": RobertaLMHead(config),
            "bin_layer": nn.Linear(config.hidden_size, 2),
            "reg_layer": nn.Linear(config.hidden_size, 1),
        }
    weights = torch.load(
        ASSET_ROOT / CHECKPOINT_NAME, map_location="cpu", weights_only=True, mmap=True,
    )["state_dict"]
    for name, head in auxiliary_heads.items():
        head.load_state_dict({key: weights[f"{name}.{key}"] for key in head.state_dict()}, strict=True, assign=True)
        head.eval().to(scorer.device)
    legacy_backbone.load_state_dict(scorer.model.base_model.state_dict(), strict=True, assign=True)
    legacy_backbone.embeddings.position_ids = scorer.model.base_model.embeddings.position_ids
    legacy_backbone.embeddings.token_type_ids = scorer.model.base_model.embeddings.token_type_ids
    legacy_backbone.eval()
    state = SimpleNamespace(
        model="roberta-base", base_model=legacy_backbone, tri_layer=scorer.model.tri_layer,
        dropout=nn.Dropout(p=0.1).eval(), **auxiliary_heads,
    )
    return lambda batch: forward(state, batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    device = parser.parse_args().device
    setup_device(device, 1)
    setup_assets()
    scorer = AlignScorer(device)
    original_class, original_forward = reference_methods()
    reference = original_class.__new__(original_class)
    reference.device = scorer.device
    reference.model = original_forward_wrapper(scorer, original_forward)
    reference.tokenizer = scorer.tokenizer
    reference.batch_size = PAIR_BATCH
    reference.verbose = False
    reference.nlg_eval_mode = MODE
    reference.softmax = nn.Softmax(dim=-1)

    cohort = load_development()
    # Include a seed-fixed real sample and deterministic long-pair edge cases.
    sample = cohort.sample(n=10, random_state=SEED).reset_index(drop=True)
    cases = [(row.response_id, row.context, row.answer) for row in sample.itertuples()]
    cases.extend([
        ("synthetic_multichunk", ("The kite is red and green. " * 100).strip(), "The kite is red. It is large."),
        ("synthetic_evidence_truncation", ("evidence " * 550).strip() + ".", "The kite is red."),
        ("synthetic_claim_fallback", "The case is closed.", ("claim " * 530).strip() + "."),
    ])
    comparisons = []
    for name, context, answer in cases:
        start = perf_counter()
        example = scorer.prepare(context, answer, audit=True)
        active = scorer.score_prepared([example])[0]
        # Small forward sub-batches bound legacy MLM memory. Upstream tokenization
        # and fallback still operate at the documented batch size.
        logits_by_pair = reference.model
        chunk_limit = 4

        def full_forward_with_memory_bound(batch):
            pieces = []
            for position in range(0, len(batch["input_ids"]), chunk_limit):
                piece = {key: values[position:position + chunk_limit] for key, values in batch.items()}
                output = logits_by_pair(piece)
                pieces.append((output.reg_label_logits, output.seq_relationship_logits, output.tri_label_logits))
            return SimpleNamespace(
                reg_label_logits=torch.cat([item[0] for item in pieces]),
                seq_relationship_logits=torch.cat([item[1] for item in pieces]),
                tri_label_logits=torch.cat([item[2] for item in pieces]),
            )

        reference.model = full_forward_with_memory_bound
        try:
            original = float(reference.nlg_eval([context], [answer])[1][0])
        finally:
            reference.model = logits_by_pair

        np.testing.assert_allclose(active, original, atol=2e-5, rtol=0)
        comparisons.append({
            "case": name, "optimized": active, "upstream": original,
            "absolute_error": abs(active - original), "pairs": len(example.inputs),
            "truncated_pairs": example.truncated_pairs, "fallback_batches": example.fallback_batches,
            "truncated_claim_pairs": example.truncated_claim_pairs, "elapsed_seconds": perf_counter() - start,
        })
    assert comparisons[-2]["truncated_pairs"] > 0 and comparisons[-2]["truncated_claim_pairs"] == 0
    assert comparisons[-1]["truncated_claim_pairs"] > 0 and comparisons[-1]["fallback_batches"] > 0
    report = {
        "device": device, "cpu_threads": 1, "max_absolute_error": max(row["absolute_error"] for row in comparisons),
        "absolute_tolerance": 2e-5, "cases": comparisons,
    }
    write_json(RESULTS / "upstream_parity.json", report)
    print(f"Verified {len(comparisons)} cases with upstream nli_sp, max error {report['max_absolute_error']:.8f}.")


if __name__ == "__main__":
    main()

