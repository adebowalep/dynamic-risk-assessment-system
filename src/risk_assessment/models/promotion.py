"""Explicit, configurable gates that a candidate must pass before deployment."""

from __future__ import annotations

from typing import Any

from risk_assessment.config import PromotionConfig


def decide(
    candidate: dict[str, Any], champion: dict[str, Any] | None, config: PromotionConfig
) -> dict[str, Any]:
    """Compare metrics computed on the *same* validation rows.

    Returns a record with every check, so rejections are auditable.
    """
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    n, positives = candidate["n"], candidate["positives"]
    per_class = min(positives, n - positives)
    check(
        "validation_size",
        n >= config.min_validation_samples,
        f"{n} rows (minimum {config.min_validation_samples})",
    )
    check(
        "validation_per_class",
        per_class >= config.min_validation_per_class,
        f"{per_class} rows in smallest class (minimum {config.min_validation_per_class})",
    )

    def at_least(name: str, value: float | None, minimum: float) -> None:
        check(name, value is not None and value >= minimum, f"{_fmt(value)} >= {minimum:.3f}")

    def at_most(name: str, value: float | None, maximum: float) -> None:
        check(name, value is not None and value <= maximum, f"{_fmt(value)} <= {maximum:.3f}")

    at_least("min_recall", candidate["recall"], config.min_recall)
    at_most("max_brier", candidate["brier"], config.max_brier)
    at_most("max_latency_ms", candidate.get("latency_ms"), config.max_latency_ms)

    if champion is not None:
        metric = config.primary_metric
        old, new = champion.get(metric), candidate.get(metric)
        if old is None or new is None:
            check("improvement", False, f"{metric} unavailable for comparison")
        else:
            check(
                "improvement",
                new - old >= config.min_improvement,
                f"{metric} {old:.3f} -> {new:.3f} (needs +{config.min_improvement:.3f})",
            )
        if champion.get("precision") is not None:
            at_least(
                "precision_retained",
                candidate["precision"],
                champion["precision"] - config.max_precision_drop,
            )

    failed = [c for c in checks if not c["passed"]]
    reason = (
        "all promotion checks passed"
        if not failed
        else "failed: " + "; ".join(f"{c['name']} ({c['detail']})" for c in failed)
    )
    return {"promote": not failed, "reason": reason, "checks": checks}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
