"""
Data validation — checks incoming data against expectations before it hits
the model. Inspired by Great Expectations but hand-rolled to avoid the
heavyweight GE dependency. Fast and dependency-light.

TODO: swap with actual Great Expectations suite if the team wants a UI for it
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationRule:
    name: str
    column: Optional[str]  # None = applies to whole dataframe
    check_fn: Any  # callable(df or series) -> bool
    severity: str = "error"  # "error" or "warning"
    description: str = ""


@dataclass
class ValidationResult:
    rule_name: str
    column: Optional[str]
    passed: bool
    severity: str
    message: str


@dataclass
class ValidationReport:
    total_rules: int
    passed: int
    failed_errors: int
    failed_warnings: int
    results: list[ValidationResult] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.failed_errors == 0


def build_default_rules(reference_df: pd.DataFrame, target_col: str) -> list[ValidationRule]:
    """
    Build validation rules from training data statistics.
    These run against new batches before prediction.
    """
    rules: list[ValidationRule] = []
    num_cols = reference_df.select_dtypes(include="number").columns.tolist()
    cat_cols = reference_df.select_dtypes(include="object").columns.tolist()

    # rule: dataset can't be empty
    rules.append(ValidationRule(
        name="non_empty_dataset",
        column=None,
        check_fn=lambda df: len(df) > 0,
        severity="error",
        description="Dataset must have at least one row",
    ))

    # rule: check for unexpected columns being totally absent — if a column
    # was in training, it should usually be in prediction too
    expected_cols = [c for c in reference_df.columns if c != target_col]
    rules.append(ValidationRule(
        name="required_columns_present",
        column=None,
        check_fn=lambda df: all(c in df.columns for c in expected_cols),
        severity="error",
        description=f"All training columns must be present: {expected_cols[:5]}...",
    ))

    for col in num_cols:
        if col == target_col:
            continue

        ref_min = float(reference_df[col].min())
        ref_max = float(reference_df[col].max())
        ref_missing_pct = reference_df[col].isnull().mean()

        # value range check — allow 50% buffer each side (not too strict)
        slack = (ref_max - ref_min) * 0.5
        rules.append(ValidationRule(
            name=f"{col}_value_range",
            column=col,
            check_fn=lambda s, lo=ref_min - slack, hi=ref_max + slack: (
                s.dropna().between(lo, hi).all() if len(s.dropna()) > 0 else True
            ),
            severity="warning",
            description=f"{col}: values expected in [{ref_min - slack:.2f}, {ref_max + slack:.2f}]",
        ))

        # missing rate check — if training had <5% missing, prod shouldn't have >20%
        if ref_missing_pct < 0.05:
            rules.append(ValidationRule(
                name=f"{col}_missing_rate",
                column=col,
                check_fn=lambda s: s.isnull().mean() < 0.20,
                severity="warning",
                description=f"{col}: missing rate should be < 20%",
            ))

    for col in cat_cols:
        if col == target_col:
            continue
        known_vals = set(reference_df[col].dropna().unique())
        rules.append(ValidationRule(
            name=f"{col}_known_categories",
            column=col,
            check_fn=lambda s, kv=known_vals: (
                s.dropna().isin(kv).mean() >= 0.80  # 20% unknown is tolerable
            ),
            severity="warning",
            description=f"{col}: at least 80% values should be in training categories",
        ))

    return rules


def validate(df: pd.DataFrame, rules: list[ValidationRule]) -> ValidationReport:
    """Run all rules against df. Returns a ValidationReport."""
    results: list[ValidationResult] = []

    for rule in rules:
        try:
            if rule.column:
                if rule.column not in df.columns:
                    passed = False
                    msg = f"Column '{rule.column}' not found in data"
                else:
                    series = df[rule.column]
                    passed = bool(rule.check_fn(series))
                    msg = "PASS" if passed else f"FAIL: {rule.description}"
            else:
                passed = bool(rule.check_fn(df))
                msg = "PASS" if passed else f"FAIL: {rule.description}"
        except Exception as e:
            passed = False
            msg = f"ERROR running rule: {e}"

        results.append(ValidationResult(
            rule_name=rule.name,
            column=rule.column,
            passed=passed,
            severity=rule.severity,
            message=msg,
        ))

    passed_count = sum(r.passed for r in results)
    failed_errors = sum(1 for r in results if not r.passed and r.severity == "error")
    failed_warnings = sum(1 for r in results if not r.passed and r.severity == "warning")

    if failed_errors > 0:
        logger.error(f"Validation: {failed_errors} errors, {failed_warnings} warnings")
    elif failed_warnings > 0:
        logger.warning(f"Validation: {failed_warnings} warnings (no errors)")
    else:
        logger.info("Validation: all rules passed")

    return ValidationReport(
        total_rules=len(rules),
        passed=passed_count,
        failed_errors=failed_errors,
        failed_warnings=failed_warnings,
        results=results,
    )
