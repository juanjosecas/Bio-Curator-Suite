# Bio Curator Suite

Python 3.11+. Deterministic chemical and tabular curation, with optional Hugging Face dataset schema inference.

## Install

```bash
pip install -e '.[huggingface,test,singlecell]'
```

Core curation remains accessible via `bio-curate` and does not require downloading models.

## Dataset profiling and semantic classification

```bash
bio-profile input.csv --backend heuristic --output report.json
bio-profile input.xlsx --backend embeddings --output report.json
bio-profile input.csv --backend zero-shot --model facebook/bart-large-mnli
```

```python
import pandas as pd
from bio_curator_suite.hf_analysis import profile_dataset, analyze_dataset, as_hf_dataset

df = pd.DataFrame({"SMILES": ["CCO"], "IC50": [32], "units": ["nM"]})
report = analyze_dataset(df, backend="heuristic")
report_hf = analyze_dataset(df, backend="embeddings")
hf_dataset = as_hf_dataset(df)
```

Supported tabular inputs: DataFrame, CSV, TSV, XLS/XLSX, Parquet (requires pyarrow), JSON and JSONL. For H5AD use the existing single-cell module. DataFrames and raw input files are not modified.

`embeddings` defaults to `sentence-transformers/all-MiniLM-L6-v2`, `zero-shot` to `facebook/bart-large-mnli`. They download pretrained weights on first use; `--local-files-only` prohibits downloads and requires cached model files. Embedding cosine similarity and zero-shot NLI scores **are not calibrated confidence probabilities**. Alias matching and modality assignment are heuristic proposals requiring scientific review. Only bounded samples (first rows, truncated values) enter text models; this is not a validation of semantic meaning. Optional model inference uses local libraries, not a hosted inference endpoint.

For existing curation functions:

```bash
bio-curate input.csv --output result.csv --smiles SMILES --value IC50 --unit units --operator relation
pytest
```

Explicit column mapping is required for transformations. Original columns are preserved alongside derived values, but CSV serialization does not guarantee byte-level fidelity. pActivity is not necessarily ChEMBL pChEMBL. Unit discrepancy flags are hypotheses rather than corrections. No GxP compliance claim. Excel uses explicit sheet selection; HDF5 is not automatically interpreted as AnnData.
