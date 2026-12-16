"""Post-selection audit for a fixed plan. A failed statistical check exits with status 2."""

import argparse
import json
from pathlib import Path

from scipy.stats import beta

from report_predictive import evaluate


def bound(losses, total, alpha=0.05):
    """One-sided Clopper-Pearson limit for lost answers conditional on a dense hit."""
    if not 0 <= losses <= total or not 0 < alpha < 1:
        raise ValueError("Invalid audit counts or significance")
    if losses == total:
        return 1.0
    return float(beta.ppf(1 - alpha, losses + 1, total - losses))


def audit(summary, limit, alpha=0.05):
    if not 0 <= limit <= 1:
        raise ValueError("Expected a probability in [0,1]")
    n = summary["modes"]["dense"]["correct"]
    lost = summary["modes"]["guarded"]["losses"]
    upper = bound(lost, n, alpha)
    return {
        "losses": lost,
        "eligible": n,
        "one_sided_upper": upper,
        "confidence": 1 - alpha,
        "max_loss_rate": limit,
        "passed": bool(n > 0 and upper <= limit),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-loss-rate", type=float, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Report verification requires assertions enabled")
    result = audit(evaluate(args.folder), args.max_loss_rate, args.alpha)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 2)
