"""Quality checks, linkage, ingestion and download safety (synthetic inputs only)."""
import csv
import zipfile

import numpy as np
import pandas as pd
import pytest

from ml.data_processing import quality
from ml.data_processing.download import UnsafeArchiveError, file_hash, safe_extract
from ml.data_processing.ingest import read_cdm_csv
from ml.data_processing.linkage import link_events
from ml.data_processing.schema import SchemaError
from tests.conftest import make_cdm_frame


def test_vector_norm_check_detects_consistent_and_inconsistent_rows():
    df = make_cdm_frame({0: [(3.0, -5.0), (2.0, -5.0)]})
    df[["relative_position_r", "relative_position_t", "relative_position_n"]] = [[3.0, 4.0, 12.0], [3.0, 4.0, 12.0]]
    df["miss_distance"] = [13.0, 26.0]  # second row wrong by 100%
    df[["relative_velocity_r", "relative_velocity_t", "relative_velocity_n"]] = 1.0
    df["relative_speed"] = np.sqrt(3.0)
    res = quality.vector_norm_checks(df)
    assert res["miss_distance_vs_norm_relative_position"]["frac_within_1pct"] == 0.5
    assert res["relative_speed_vs_norm_relative_velocity"]["frac_within_1pct"] == 1.0


def test_covariance_det_reconstruction_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3))
    cov = a @ a.T + 3 * np.eye(3)
    sig = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sig, sig)
    df = pd.DataFrame({"t_sigma_r": [sig[0]], "t_sigma_t": [sig[1]], "t_sigma_n": [sig[2]],
                       "t_ct_r": [corr[1, 0]], "t_cn_r": [corr[2, 0]], "t_cn_t": [corr[2, 1]]})
    assert np.isclose(quality.reconstruct_position_cov_det(df, "t_").iloc[0], np.linalg.det(cov))


def test_missing_blocks_group_columns_missing_together():
    df = pd.DataFrame({"a": [1, np.nan, np.nan], "b": [1, np.nan, np.nan], "c": [np.nan, 1, 1], "d": [1, 1, 1]})
    blocks = quality.missing_blocks(df)
    assert {tuple(b["columns"]) for b in blocks} == {("a", "b"), ("c",)}


def test_linkage_matches_same_events_despite_float_noise_and_new_ids():
    a = make_cdm_frame({0: [(3.0, -5.0), (1.0, -4.0)], 1: [(4.0, -7.0)]})
    for df in (a,):
        df[["miss_distance", "relative_speed", "t_j2k_sma", "c_j2k_sma"]] = [100.0, 10.0, 7000.0, 7001.0]
    b = a.copy()
    b["event_id"] = b["event_id"].map({0: 50, 1: 60})
    b["time_to_tca"] = b["time_to_tca"] * (1 + 1e-15)  # formatting noise between files
    mapping, diag = link_events(a, b)
    assert diag["matched"] == 2 and diag["left_unmatched"] == 0
    assert dict(zip(mapping.left_event_id, mapping.right_event_id)) == {0: 50, 1: 60}


def test_read_cdm_csv_is_exact_and_adds_provenance(tmp_path):
    df = make_cdm_frame({7: [(3.141592653589793, -6.000000000000001), (0.1, -30.0)]})
    path = tmp_path / "toy.csv"
    df.to_csv(path, index=False)
    out = read_cdm_csv(path)
    assert out["source_row"].tolist() == [0, 1]
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [float(r["time_to_tca"]) for r in rows] == out["time_to_tca"].tolist()  # bit-exact round trip
    assert out["risk"].iloc[0] == -6.000000000000001


def test_read_cdm_csv_rejects_schema_mismatch(tmp_path):
    path = tmp_path / "bad.csv"
    make_cdm_frame({0: [(3.0, -5.0)]}).drop(columns=["miss_distance"]).to_csv(path, index=False)
    with pytest.raises((SchemaError, ValueError)):
        read_cdm_csv(path)


def test_safe_extract_rejects_path_traversal(tmp_path):
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(UnsafeArchiveError):
        safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_and_hash(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("dir/a.txt", "hello")
    written = safe_extract(good, tmp_path / "out")
    assert (tmp_path / "out" / "dir" / "a.txt").read_text() == "hello" and len(written) == 1
    assert safe_extract(good, tmp_path / "out") == []  # idempotent
    assert file_hash(tmp_path / "out" / "dir" / "a.txt") == "5d41402abc4b2a76b9719d911017c592"
