"""Deterministic profiling and optional Hugging Face semantic tagging."""
from pathlib import Path
import re
import pandas as pd
import numpy as np
from .ingest import ingest
from .semantic import ALIASES

DESCRIPTIONS = {
    "SMILES": "SMILES chemical molecular structure",
    "INCHIKEY": "InChIKey chemical compound identifier",
    "COMPOUND_ID": "chemical molecule compound identifier",
    "TARGET_ID": "pharmacological protein target identifier",
    "MUTANT_INFO": "protein mutation sequence variant",
    "BIOACTIVITY_VALUE": "biochemical activity IC50 EC50 Ki Kd potency",
    "BIOACTIVITY_TYPE": "activity endpoint IC50 EC50 Ki Kd",
    "UNIT": "measurement unit nanomolar micromolar molarity",
    "RELATION_OPERATOR": "comparison operator less than greater than",
    "ASSAY_ID": "biological experiment assay identifier",
    "ASSAY_CONFIDENCE": "bioassay confidence quality score",
    "CELL_TYPE": "cell type cell lineage",
    "TISSUE": "anatomical tissue organ",
    "DISEASE": "medical disease diagnosis",
    "GENE_ENSEMBL_ID": "Ensembl gene identifier ENSG",
}

def _frame(source, sheet=0):
    if isinstance(source, pd.DataFrame):
        return source
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    return ingest(path, sheet=sheet)

def profile_dataset(source, *, sheet=0, sample_rows=12):
    if sample_rows < 1:
        raise ValueError("sample_rows must be positive")
    df = _frame(source, sheet)
    if not df.columns.is_unique:
        raise ValueError("Duplicate column names are ambiguous")
    columns = []
    for name in df.columns:
        s = df[name]
        samples = list(dict.fromkeys(str(v).replace("\n", " ")[:120] for v in s.dropna().head(sample_rows)))
        present = int(s.notna().sum())
        numeric = int(pd.to_numeric(s, errors="coerce").notna().sum())
        columns.append({"name": str(name), "dtype": str(s.dtype),
                        "missing": int(s.isna().sum()), "nonmissing": present,
                        "missing_fraction": float(s.isna().mean()) if len(s) else 0.,
                        "numeric_fraction": numeric / present if present else 0.,
                        "samples": samples})
    return {"rows": int(len(df)), "columns_count": len(columns), "columns": columns,
            "source_type": "dataframe" if isinstance(source, pd.DataFrame) else "file"}

def _scores(texts, labels, model_name, backend, offline):
    if backend == "embeddings":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("pip install -e '.[huggingface]'") from exc
        encoder = SentenceTransformer(model_name, local_files_only=offline, trust_remote_code=False)
        vectors = np.asarray(encoder.encode(texts + list(labels.values()),
                             normalize_embeddings=True, convert_to_numpy=True))
        return vectors[:len(texts)] @ vectors[len(texts):].T
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("pip install -e '.[huggingface]'") from exc
    if offline:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, trust_remote_code=False)
        classifier = pipeline("zero-shot-classification", model=model, tokenizer=tokenizer, device=-1)
    else:
        classifier = pipeline("zero-shot-classification", model=model_name, device=-1, trust_remote_code=False)
    rows = classifier(texts, candidate_labels=list(labels), multi_label=False,
                      hypothesis_template="This column contains {}.")
    if isinstance(rows, dict):
        rows = [rows]
    return np.asarray([[dict(zip(row["labels"], row["scores"]))[label] for label in labels] for row in rows])

def analyze_dataset(source, *, backend="heuristic", model_name=None, threshold=.7,
                    sample_rows=12, sheet=0, local_files_only=False):
    if backend not in ("heuristic", "embeddings", "zero-shot"):
        raise ValueError("Invalid backend")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    info = profile_dataset(source, sheet=sheet, sample_rows=sample_rows)
    columns = info["columns"]
    names = list(DESCRIPTIONS)
    model_name = model_name or {"embeddings": "sentence-transformers/all-MiniLM-L6-v2",
                                "zero-shot": "facebook/bart-large-mnli"}.get(backend)
    scores = None
    if columns and backend != "heuristic":
        texts = [(f"Column {c['name']}; data type {c['dtype']}; examples: " +
                  ", ".join(c["samples"][:5]))[:600] for c in columns]
        scores = _scores(texts, DESCRIPTIONS, model_name, backend, local_files_only)
    annotations = []
    for i, col in enumerate(columns):
        key = re.sub(r"\W+", "_", col["name"].lower()).strip("_")
        alias = next((k for k, v in ALIASES.items() if key in v), None)
        sample = col["samples"]
        signature = None
        if sample and sum(bool(re.fullmatch(r"ENSG\d{11}(?:\.\d+)?", v)) for v in sample) / len(sample) >= .8:
            signature = "GENE_ENSEMBL_ID"
        if sample and sum(bool(re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", v)) for v in sample) / len(sample) >= .8:
            signature = "INCHIKEY"
        if signature or alias:
            kind, score, method = signature or alias, 1., "format_pattern" if signature else "header_alias"
        elif scores is not None:
            j = int(scores[i].argmax())
            score, method = float(scores[i,j]), backend
            kind = names[j] if score >= threshold else "UNKNOWN"
        else:
            kind, score, method = "UNKNOWN", 0., "no_match"
        annotations.append({"col_name": col["name"], "inferred_type": kind,
                            "score": round(score, 5), "method": method,
                            "score_kind": "rule_match" if method in ("format_pattern", "header_alias") else
                                          "cosine_similarity" if method == "embeddings" else
                                          "nli_score" if method == "zero-shot" else "none",
                            "needs_human_review": kind == "UNKNOWN"})
    kinds = {a["inferred_type"] for a in annotations}
    if "BIOACTIVITY_VALUE" in kinds and kinds.intersection({"SMILES", "COMPOUND_ID", "TARGET_ID"}):
        modality = "bioactivity"
    elif kinds.intersection({"SMILES", "INCHIKEY"}):
        modality = "chemical_structures"
    elif "CELL_TYPE" in kinds and kinds.intersection({"TISSUE", "GENE_ENSEMBL_ID"}):
        modality = "single_cell_metadata"
    elif "GENE_ENSEMBL_ID" in kinds:
        modality = "omics"
    elif "DISEASE" in kinds:
        modality = "clinical"
    else:
        modality = "generic_tabular"
    return {"profile": info, "annotations": annotations,
            "dataset_classification": {"label": modality, "method": "rules_on_column_annotations",
                                       "confidence_calibrated": False},
            "backend": backend, "model_name": model_name, "threshold": threshold}

def as_hf_dataset(source, *, sheet=0):
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError("pip install -e '.[huggingface]'") from exc
    return Dataset.from_pandas(_frame(source, sheet), preserve_index=False)
