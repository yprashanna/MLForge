"""
Data validation tests.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from validation.data_validator import ValidationRule, build_default_rules, validate


@pytest.fixture
def ref_df():
    np.random.seed(0)
    return pd.DataFrame({
        "age": np.random.randint(18, 65, 200),
        "income": np.random.normal(50000, 10000, 200),
        "category": np.random.choice(["A", "B", "C"], 200),
        "target": np.random.choice([0, 1], 200),
    })


def test_build_default_rules(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    assert len(rules) > 0
    # should have at least the non-empty and required-columns rules
    rule_names = [r.name for r in rules]
    assert "non_empty_dataset" in rule_names
    assert "required_columns_present" in rule_names


def test_validate_clean_data(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    report = validate(ref_df, rules)
    # all rules should pass on the training data itself
    assert report.failed_errors == 0
    assert report.is_valid


def test_validate_empty_dataframe(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    empty_df = pd.DataFrame(columns=ref_df.columns)
    report = validate(empty_df, rules)
    assert not report.is_valid  # non_empty_dataset rule should fail


def test_validate_missing_required_column(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    df_missing = ref_df.drop(columns=["income"])
    report = validate(df_missing, rules)
    assert not report.is_valid


def test_validate_out_of_range_values(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    df_bad = ref_df.copy()
    # set age to extreme values way outside training range
    df_bad["age"] = 99999
    report = validate(df_bad, rules)
    # should have at least a warning
    assert report.failed_warnings > 0 or report.failed_errors > 0


def test_validate_unknown_categories(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    df_new_cat = ref_df.copy()
    df_new_cat["category"] = "TOTALLY_NEW_CATEGORY"  # never seen in training
    report = validate(df_new_cat, rules)
    # should flag as warning
    assert report.failed_warnings > 0


def test_validate_custom_rule():
    """Custom rules should work the same way as built-in ones."""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    rules = [
        ValidationRule(
            name="x_is_positive",
            column="x",
            check_fn=lambda s: (s > 0).all(),
            severity="error",
            description="x must be positive",
        )
    ]
    report = validate(df, rules)
    assert report.is_valid
    assert report.passed == 1


def test_validate_report_structure(ref_df):
    rules = build_default_rules(ref_df, target_col="target")
    report = validate(ref_df, rules)
    assert report.total_rules == len(rules)
    assert report.passed + report.failed_errors + report.failed_warnings <= report.total_rules + report.passed
    # all results have required fields
    for r in report.results:
        assert hasattr(r, "rule_name")
        assert hasattr(r, "passed")
        assert hasattr(r, "severity")
        assert r.severity in ["error", "warning"]
