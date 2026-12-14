import pandas as pd
import pytest
from bio_curator_suite.hf_analysis import analyze_dataset, profile_dataset

def test_heuristic_and_unchanged():
    df = pd.DataFrame({"SMILES": ["CCO", "CCN"], "IC50": [12, 15], "units": ["nM", "nM"]})
    original = df.copy(deep=True)
    result = analyze_dataset(df)
    assert result["dataset_classification"]["label"] == "bioactivity"
    assert [a["inferred_type"] for a in result["annotations"]] == ["SMILES", "BIOACTIVITY_VALUE", "UNIT"]
    pd.testing.assert_frame_equal(original, df)

def test_missing_unknown():
    result = analyze_dataset(pd.DataFrame({"misc": [None, "hello", None]}))
    assert result["profile"]["columns"][0]["missing"] == 2
    assert result["annotations"][0]["needs_human_review"]

def test_ensembl_and_empty():
    result = analyze_dataset(pd.DataFrame({"x": ["ENSG00000141510", "ENSG00000171862"]}))
    assert result["annotations"][0]["inferred_type"] == "GENE_ENSEMBL_ID"
    assert profile_dataset(pd.DataFrame())["columns_count"] == 0

def test_csv(tmp_path):
    file = tmp_path / "data.csv"
    pd.DataFrame({"assay_id": ["1"]}).to_csv(file, index=False)
    assert analyze_dataset(file)["annotations"][0]["inferred_type"] == "ASSAY_ID"

def test_bad_parameters():
    with pytest.raises(ValueError):
        analyze_dataset(pd.DataFrame(), backend="wrong")
    with pytest.raises(ValueError):
        analyze_dataset(pd.DataFrame(), threshold=3)
    with pytest.raises(ValueError):
        profile_dataset(pd.DataFrame(), sample_rows=0)

def test_duplicates():
    with pytest.raises(ValueError, match="Duplicate"):
        profile_dataset(pd.DataFrame([[1, 2]], columns=["x", "x"]))

def test_embedded_backend_stub(monkeypatch):
    from bio_curator_suite import hf_analysis
    import numpy as np
    def mock(texts, labels, model, backend, offline):
        score = np.zeros((len(texts), len(labels)))
        score[:, list(labels).index("TISSUE")] = .95
        return score
    monkeypatch.setattr(hf_analysis, "_scores", mock)
    report = analyze_dataset(pd.DataFrame({"unknown_name": ["liver"]}), backend="embeddings")
    assert report["annotations"][0]["inferred_type"] == "TISSUE"
    assert report["annotations"][0]["score_kind"] == "cosine_similarity"
