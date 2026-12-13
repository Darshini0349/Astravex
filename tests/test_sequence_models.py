"""Phase 4 sequence models: leakage guards, padding invariance and the protocol adapter.

SYNTHETIC DATA NOTICE: the sequences built here are random toy CDM histories used ONLY to test software logic.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ml.config import load_config  # noqa: E402
from ml.data_processing.schema import EXPECTED_COLUMNS  # noqa: E402
from ml.deep_learning.model import SequenceScore  # noqa: E402
from ml.deep_learning.networks import build_network  # noqa: E402
from ml.deep_learning.sequences import build_store  # noqa: E402

TRAIN_CFG = {"epochs": 30, "batch_size": 32, "learning_rate": 0.01, "weight_decay": 0.0, "grad_clip_norm": 1.0,
             "pos_weight_cap": 50.0, "regression_weight": 0.5, "huber_delta": 1.0, "regression_clip": -10.0,
             "input_clip": 8.0}
ARCH = {"gru": {"hidden": 16, "layers": 1, "dropout": 0.0}, "lstm": {"hidden": 16, "layers": 1, "dropout": 0.0},
        "tcn": {"channels": 16, "levels": 3, "kernel_size": 3, "dropout": 0.0}}


def seq_frame(n_events: int = 60, seed: int = 0) -> pd.DataFrame:
    """Long-format input CDMs shaped like ``sequences.parquet`` (time_to_tca >= 2 d, strictly decreasing)."""
    rng = np.random.default_rng(seed)
    numeric = [c for c in EXPECTED_COLUMNS if c not in ("event_id", "mission_id", "c_object_type", "time_to_tca", "risk")]
    rows = []
    for k in range(n_events):
        n = int(rng.integers(1, 8))
        ttca = np.sort(rng.uniform(2.0, 7.0, n))[::-1]
        risk = rng.uniform(-30.0, -3.0, n)
        for s in range(n):
            row = dict(zip(numeric, rng.normal(size=len(numeric))))
            row.update(event_key=1000 + k, step=s, source="train", time_to_tca=ttca[s], risk=risk[s],
                       c_object_type="DEBRIS")
            rows.append(row)
    return pd.DataFrame(rows)


def test_store_pads_right_and_keeps_latest_risk():
    seq = seq_frame()
    store = build_store(seq, cutoff_days=2.0)
    counts = seq.groupby("event_key").size()
    assert store.values.shape[:2] == (len(counts), counts.max())
    assert np.array_equal(store.lengths, counts.loc[store.index].to_numpy())
    for i, n in enumerate(store.lengths):
        assert np.isnan(store.values[i, n:]).all() and not np.isnan(store.values[i, :n, 0]).any()
    last = seq.sort_values(["event_key", "step"]).groupby("event_key")["risk"].last()
    assert np.allclose(store.latest_risk, last.loc[store.index].to_numpy())


def test_store_rejects_cdms_after_the_cutoff():
    seq = seq_frame()
    seq.loc[seq.index[3], "time_to_tca"] = 1.5
    with pytest.raises(ValueError, match="cutoff"):
        build_store(seq, cutoff_days=2.0)


@pytest.mark.parametrize("arch", ["gru", "lstm", "tcn"])
def test_padding_never_reaches_the_output(arch):
    torch.manual_seed(0)
    net = build_network(arch, 5, ARCH[arch]).eval()
    x = torch.randn(6, 9, 5)
    lengths = torch.tensor([1, 3, 9, 4, 7, 2])
    x2 = x.clone()
    for i, n in enumerate(lengths.tolist()):
        x2[i, n:] = torch.randn(9 - n, 5) * 100  # garbage in the padded positions
    with torch.no_grad():
        a, b = net(x, lengths), net(x2, lengths)
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)


def test_tcn_receptive_field_covers_longest_history():
    net = build_network("tcn", 5, {"channels": 8, "levels": 3, "kernel_size": 3})
    assert net.encoder.receptive_field >= 17  # longest ESA input history (Phase 2 report)


def test_scaler_is_fitted_on_training_events_only():
    seq = seq_frame()
    store = build_store(seq, 2.0)
    y_reg = pd.Series(-8.0, index=store.index)
    train = store.index[:30]
    model = SequenceScore(store, y_reg, "gru", ARCH["gru"], {**TRAIN_CFG, "epochs": 1}, seed=0)
    model.fit(pd.DataFrame(index=train), np.zeros(30))
    col = store.feature_names.index("risk")
    in_train = seq[seq["event_key"].isin(train)]["risk"]
    assert model.center_[col] == pytest.approx(in_train.mean(), rel=1e-5)
    assert model.center_[col] != pytest.approx(seq["risk"].mean(), rel=1e-5)


def test_sequence_model_learns_a_separable_signal():
    """Label = latest risk >= -6: every architecture must rank positives above negatives after a short fit."""
    from sklearn.metrics import roc_auc_score

    seq = seq_frame(n_events=80, seed=1)
    store = build_store(seq, 2.0)
    y = (store.latest_risk >= -6).astype(int)
    y_reg = pd.Series(np.where(y == 1, -5.0, -30.0), index=store.index)
    X = pd.DataFrame(index=store.index)
    for arch in ("gru", "tcn"):
        m = SequenceScore(store, y_reg, arch, ARCH[arch], TRAIN_CFG, seed=0).fit(X, y)
        assert roc_auc_score(y, m.score(X)) > 0.9
        yhat = m.predict(X)
        assert np.isfinite(yhat).all() and (yhat > -40).all()


cfg = load_config()
needs_data = pytest.mark.skipif(not (cfg.model_ready_dir / "sequences.parquet").exists(),
                                reason="model-ready data not built")


@pytest.mark.realdata
@needs_data
def test_real_sequences_match_event_table():
    store = build_store(pd.read_parquet(cfg.model_ready_dir / "sequences.parquet"), cfg.problem.cutoff_days)
    ev = pd.read_parquet(cfg.model_ready_dir / "events.parquet")
    assert set(ev.index[ev["eligible"]]) <= set(store.index)
    assert np.allclose(store.latest_risk, ev.loc[store.index, "latest_input_risk"].to_numpy())
    assert np.array_equal(store.lengths, ev.loc[store.index, "n_input_cdms"].to_numpy())
