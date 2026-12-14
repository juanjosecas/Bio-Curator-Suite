# Bio Curator Suite

Initial executable implementation. Python 3.11+. Install `pip install -e '.[test,singlecell]'`.

```bash
bio-curate input.csv --output results.csv --smiles SMILES --value IC50 --unit units --operator relation
pytest
```

Explicit column mapping is required for transformations. Semantic suggestions are recorded in the audit; optional LLM annotation is available through the Python API. Original columns are preserved in memory and exported alongside derived values. CSV serialization does not guarantee byte-level fidelity. pActivity is not necessarily ChEMBL pChEMBL. Unit discrepancy flags are hypotheses, not corrections. Use keys including target, assay and endpoint when comparing activities.

Docker: build with `docker build -t bio-curator .` and run with `--network none --read-only --cap-drop ALL --security-opt no-new-privileges --memory 4g --cpus 2 --tmpfs /tmp`, mounting input read-only and a writable output directory. The container runs as UID 65534; configure output permissions accordingly.

Limitations: Excel uses explicit sheet selection rather than structural compression; HDF5 is inspected, not interpreted as AnnData. H5AD curation loads into RAM; no full ontology validation. No trained embedding classifier, LangGraph loop, CAPRICHO integration or generated-code execution yet. No GxP compliance claim.
