import pandas as pd
import pytest

from ml.data_processing.schema import (
    COLUMN_SPECS,
    EXPECTED_COLUMNS,
    SchemaError,
    expected_columns,
    pandas_dtypes,
    validate_columns,
)


def test_103_unique_columns_all_documented():
    assert len(EXPECTED_COLUMNS) == 103
    assert len(set(EXPECTED_COLUMNS)) == 103
    assert set(EXPECTED_COLUMNS) == set(COLUMN_SPECS)


def test_target_and_chaser_blocks_are_symmetric():
    t = {c[2:] for c in EXPECTED_COLUMNS if c.startswith("t_")}
    c = {c[2:] for c in EXPECTED_COLUMNS if c.startswith("c_")} - {"object_type"}
    assert t == c and len(t) == 40


def test_only_object_type_is_non_numeric():
    dtypes = pandas_dtypes()
    assert [k for k, v in dtypes.items() if v not in ("float64", "int64")] == ["c_object_type"]


def test_private_label_column_replaces_risk():
    cols = expected_columns(private_labels=True)
    assert "true_risk" in cols and "risk" not in cols and len(cols) == 103


def test_validate_columns_rejects_missing_and_extra():
    df = pd.DataFrame(columns=list(EXPECTED_COLUMNS))
    validate_columns(df)
    with pytest.raises(SchemaError):
        validate_columns(df.drop(columns=["risk"]))
    with pytest.raises(SchemaError):
        validate_columns(df.assign(extra=1))
