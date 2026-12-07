"""Pinned AlignScore-base assets and default nli_sp inference on CPU or CUDA."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from time import sleep
from zipfile import ZipFile

import nltk
import requests
import torch
from nltk.tokenize import sent_tokenize
from torch import nn
from transformers import AutoConfig, AutoTokenizer, RobertaModel


CHECKPOINT_REVISION = "305980e6d9de26a2a418f98805d42866ab281bcb"
IMPLEMENTATION_REVISION = "a0936d5afee642a46b22f6c02a163478447aa493"
ROBERTA_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
PUNKT_REVISION = "4f15a3d89eefe9748ec1c05be495d91289197155"
CHECKPOINT_NAME = "AlignScore-base.ckpt"
MODE = "nli_sp"
PAIR_BATCH = 32  # documented upstream batch size; also defines fallback group boundaries
ASSET_ROOT = Path("data/alignscore")

checkpoint_url = "https://huggingface.co/yzha/AlignScore/resolve/"
roberta_url = f"https://huggingface.co/FacebookAI/roberta-base/resolve/{ROBERTA_REVISION}/"
github_url = f"https://raw.githubusercontent.com/yuh-zha/AlignScore/{IMPLEMENTATION_REVISION}/"
nltk_url = f"https://raw.githubusercontent.com/nltk/nltk_data/{PUNKT_REVISION}/packages/tokenizers/"

ASSETS = {
    CHECKPOINT_NAME: (
        f"{checkpoint_url}{CHECKPOINT_REVISION}/{CHECKPOINT_NAME}?download=true",
        "6aedb637f0596ab29baef91e94466a57f032e02feea654978518919fe0981607",
    ),
    "punkt_tab.zip": (
        f"{nltk_url}punkt_tab.zip",
        "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    ),
    **{
        f"roberta-base/{name}": (f"{roberta_url}{name}", checksum)
        for name, checksum in {
            "config.json": "ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9",
            "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
            "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
            "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
            "vocab.json": "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655",
        }.items()
    },
    **{
        f"upstream/{name}": (f"{github_url}src/alignscore/{name}", checksum)
        for name, checksum in {
            "alignscore.py": "51d7264e9bd44c2fea2a3c7aae8654d13b7a6c5bdd0d91d90f1a1457e9dee94f",
            "inference.py": "f116ce3bf3c4840d27ff8a55bbe1502db48c2e105fd5d2c0d91c23866aeaf368",
            "model.py": "59ee0f17b40cb7521d3c07010a42253e524418940bfb840f006b6cee9148ee55",
        }.items()
    },
    "upstream/LICENSE": (
        f"{github_url}LICENSE",
        "4051f24cdefbb6ea00416a0c5b9f4b5f38d0600216174a7782ae096f63b3656a",
    ),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_asset(path, url, checksum):
    if path.is_file() and sha256(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        stream.write(block)
            if sha256(partial) != checksum:
                raise ValueError(f"Unexpected SHA-256 for {path}")
            partial.replace(path)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def setup_assets():
    for relative, (url, checksum) in ASSETS.items():
        fetch_asset(ASSET_ROOT / relative, url, checksum)
    # Use the verified archive directly, so an unverified NLTK data directory cannot override it.
    resource_root = ASSET_ROOT / "nltk_data"
    files = ("abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt")
    with ZipFile(ASSET_ROOT / "punkt_tab.zip") as archive:
        for filename in files:
            path = f"tokenizers/punkt_tab/english/{filename}"
            output = resource_root / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(f"punkt_tab/english/{filename}"))
    nltk.data.path.insert(0, str(resource_root.resolve()))


class AlignmentNLI(nn.Module):
    """The original checkpoint's RoBERTa encoder, pooler and three-way head."""

    def __init__(self, config):
        super().__init__()
        self.base_model = RobertaModel(config)
        self.tri_layer = nn.Linear(config.hidden_size, 3)

    @classmethod
    def load_original(cls):
        config = AutoConfig.from_pretrained(ASSET_ROOT / "roberta-base", local_files_only=True)
        config._attn_implementation = "sdpa"
        path = ASSET_ROOT / CHECKPOINT_NAME
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        weights = payload["state_dict"]
        with torch.device("meta"):
            model = cls(config)
        # Hugging Face creates non-persistent position and token-type buffers.
        # They do not appear in the 2023 checkpoint.
        embeddings = model.base_model.embeddings
        embeddings.position_ids = torch.arange(config.max_position_embeddings).expand((1, -1))
        embeddings.token_type_ids = torch.zeros((1, config.max_position_embeddings), dtype=torch.long)
        active = {key: weights[key] for key in model.state_dict()}
        model.load_state_dict(active, strict=True, assign=True)
        return model.eval()

    def forward(self, batch):
        representation = self.base_model(**batch).pooler_output
        return self.tri_layer(representation)


@dataclass
class Pairs:
    inputs: list
    chunks: int
    sentences: int
    max_untruncated_tokens: int
    truncated_pairs: int
    fallback_batches: int
    truncated_claim_pairs: int


@lru_cache(maxsize=16)
def context_chunks(context):
    sentences = sent_tokenize(context) or [""]
    approximate_count = len(context.strip().split()) // 350 + 1
    sentences_per_chunk = max(len(sentences) // approximate_count, 1)
    return [
        " ".join(sentences[start:start + sentences_per_chunk])
        for start in range(0, len(sentences), sentences_per_chunk)
    ]


class AlignScorer:
    def __init__(self, device):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            ASSET_ROOT / "roberta-base", local_files_only=True, use_fast=True, verbose=False,
        )
        if self.tokenizer.model_max_length != 512:
            raise ValueError("Unexpected RoBERTa paired-input limit")
        self.model = AlignmentNLI.load_original().to(self.device)

    def prepare(self, context, answer, audit=False):
        chunks = context_chunks(context)
        sentences = sent_tokenize(answer)
        if not sentences:
            raise ValueError("nli_sp is undefined for a zero-sentence response")
        left = [chunk for chunk in chunks for _ in sentences]
        right = sentences * len(chunks)
        encoded = []
        fallbacks = 0
        for start in range(0, len(left), PAIR_BATCH):
            premises = left[start:start + PAIR_BATCH]
            hypotheses = right[start:start + PAIR_BATCH]
            try:
                batch = self.tokenizer(premises, hypotheses, truncation="only_first")
            except Exception as error:
                if "Truncation error" not in str(error):
                    raise
                fallbacks += 1
                batch = self.tokenizer(premises, hypotheses, truncation="longest_first")
            encoded.extend(batch["input_ids"])

        max_length = 0
        truncated = 0
        truncated_claims = 0
        if audit:
            chunk_tokens = self.tokenizer(chunks, add_special_tokens=False)["input_ids"]
            claim_ids = self.tokenizer(sentences, add_special_tokens=False)["input_ids"]
            pair_specials = self.tokenizer.num_special_tokens_to_add(pair=True)
            full_lengths = [
                len(chunk) + len(claim) + pair_specials
                for chunk in chunk_tokens for claim in claim_ids
            ]
            max_length = max(full_lengths)
            truncated = sum(length > self.tokenizer.model_max_length for length in full_lengths)
            # RoBERTa pair format is <s> context </s></s> claim </s>.
            # Use the fast tokenizer's sequence IDs if any batch used longest-first.
            if fallbacks:
                for start in range(0, len(left), PAIR_BATCH):
                    premises = left[start:start + PAIR_BATCH]
                    hypotheses = right[start:start + PAIR_BATCH]
                    try:
                        batch = self.tokenizer(premises, hypotheses, truncation="only_first")
                    except Exception as error:
                        if "Truncation error" not in str(error):
                            raise
                        batch = self.tokenizer(premises, hypotheses, truncation="longest_first")
                    for idx, claim in enumerate(hypotheses):
                        retained = batch.sequence_ids(idx).count(1)
                        truncated_claims += retained < len(claim_ids[(start + idx) % len(sentences)])

        return Pairs(encoded, len(chunks), len(sentences), max_length, truncated, fallbacks, truncated_claims)

    @torch.inference_mode()
    def score_prepared(self, prepared, batch_size=PAIR_BATCH, amp=False):
        inputs = [ids for example in prepared for ids in example.inputs]
        if not inputs:
            return []
        order = sorted(range(len(inputs)), key=lambda index: len(inputs[index]))
        restored = torch.empty(len(inputs), dtype=torch.float32)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = self.tokenizer.pad(
                {"input_ids": [inputs[index] for index in indices]},
                pad_to_multiple_of=8, return_tensors="pt",
            ).to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = self.model(batch)
            restored[indices] = logits.float().softmax(dim=-1)[:, 0].cpu()

        scores = []
        start = 0
        for example in prepared:
            end = start + len(example.inputs)
            matrix = restored[start:end].reshape(example.chunks, example.sentences)
            scores.append(matrix.max(dim=0).values.mean().item())
            start = end
        return scores

    def score_text(self, context, answer):
        # No context memoization in latency measurements.
        context_chunks.cache_clear()
        return self.score_prepared([self.prepare(context, answer)])[0]

