"""Stage 7.3: Trust-aware decision engine (SURE / POSSIBLE / CANNOT_TELL).

Checks global crop mismatch BEFORE any crop-specific filtering (AGENTS.md Gate D),
and enforces explicit precedence:
  1. crop_mismatch=True  -> CANNOT_TELL (always, regardless of set size or top prob)
  2. set_size == 1 and top_prob >= SURE_PROB_THRESHOLD -> SURE
  3. 2 <= set_size <= POSSIBLE_MAX_SET_SIZE -> POSSIBLE
  4. otherwise (empty set, larger set, or low top prob) -> CANNOT_TELL
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

import config  # noqa: E402
from src.calibration import load_conformal, prediction_set  # noqa: E402

LABEL_MAP: dict[str, str] = {
    "SURE": "HIGH CONFIDENCE",
    "POSSIBLE": "POSSIBLE MATCHES",
    "CANNOT_TELL": "UNABLE TO IDENTIFY",
}


def _validate_probs(probs: dict[str, float]) -> None:
    """Validate that probs is non-empty and contains known class keys."""
    if not probs:
        raise ValueError("probs dictionary must be non-empty.")
    unknown = [k for k in probs if k not in config.CLASSES]
    if unknown:
        raise ValueError(f"Unknown class key(s) in probs: {unknown}")


def check_crop_mismatch(
    probs: dict[str, float],
    selected_crop: str,
    mismatch_conf_threshold: float | None = None,
) -> bool:
    """Return True if global top-1 class belongs to another supported crop with sufficient prob.

    Always inspects full global probabilities across all supported classes BEFORE
    crop-specific filtering (AGENTS.md Gate D).
    """
    _validate_probs(probs)
    if selected_crop not in config.CROPS:
        raise ValueError(
            f"Unsupported crop '{selected_crop}'. Expected one of: {config.CROPS}"
        )

    eff_thr = (
        config.MISMATCH_CONF_THRESHOLD
        if mismatch_conf_threshold is None
        else mismatch_conf_threshold
    )
    if eff_thr is None:
        raise ValueError(
            "Missing required threshold MISMATCH_CONF_THRESHOLD in config.py."
        )

    top_class = max(probs.keys(), key=lambda c: (float(probs[c]), c))
    top_crop = top_class.split("___")[0]
    top_prob = float(probs[top_class])
    return (top_crop != selected_crop) and (top_prob >= float(eff_thr))


def decide(
    probs: dict[str, float],
    crop_mismatch: bool = False,
    q_hat: float | None = None,
    sure_prob_threshold: float | None = None,
    possible_max_set_size: int | None = None,
) -> dict[str, Any]:
    """Map calibrated global probabilities and crop_mismatch flag to a trust decision."""
    _validate_probs(probs)

    eff_sure_thr = (
        config.SURE_PROB_THRESHOLD
        if sure_prob_threshold is None
        else sure_prob_threshold
    )
    eff_max_possible = (
        config.POSSIBLE_MAX_SET_SIZE
        if possible_max_set_size is None
        else possible_max_set_size
    )
    missing = [
        name
        for name, val in [
            ("SURE_PROB_THRESHOLD", eff_sure_thr),
            ("POSSIBLE_MAX_SET_SIZE", eff_max_possible),
        ]
        if val is None
    ]
    if missing:
        raise ValueError(
            f"Missing required decision threshold(s): {', '.join(missing)}."
        )

    assert eff_sure_thr is not None
    assert eff_max_possible is not None

    eff_q_hat = float(load_conformal()["q_hat"]) if q_hat is None else float(q_hat)
    pset = prediction_set(probs, eff_q_hat)
    set_size = len(pset)

    top_class = max(probs.keys(), key=lambda c: (float(probs[c]), c))
    top_prob = float(probs[top_class])

    # Explicit precedence: crop_mismatch ALWAYS overrides set size and top prob.
    if crop_mismatch:
        code = "CANNOT_TELL"
        reason = "crop_mismatch"
    elif set_size == 1 and top_prob >= float(eff_sure_thr):
        code = "SURE"
        reason = "single_confident_match"
    elif 2 <= set_size <= int(eff_max_possible):
        code = "POSSIBLE"
        reason = "ambiguous_candidate_set"
    elif set_size == 0:
        code = "CANNOT_TELL"
        reason = "empty_set"
    elif set_size == 1:
        code = "CANNOT_TELL"
        reason = "low_top_prob"
    else:
        code = "CANNOT_TELL"
        reason = "set_too_large"

    return {
        "code": code,
        "label": LABEL_MAP[code],
        "reason": reason,
        "crop_mismatch": bool(crop_mismatch),
        "top_class": top_class,
        "top_prob": top_prob,
        "prediction_set": pset,
        "set_size": set_size,
        "q_hat": eff_q_hat,
    }


def _run_smoke_test() -> None:
    """Exercise all 8 synthetic decision branches (reads zero dataset files)."""
    classes = config.CLASSES
    locked_q = float(load_conformal()["q_hat"])
    print(
        f"Loaded locked q_hat={locked_q:.6f} | SURE_PROB_THRESHOLD={config.SURE_PROB_THRESHOLD} | "
        f"POSSIBLE_MAX_SET_SIZE={config.POSSIBLE_MAX_SET_SIZE} | "
        f"MISMATCH_CONF_THRESHOLD={config.MISMATCH_CONF_THRESHOLD}\n"
    )

    def make_probs(overrides: dict[str, float]) -> dict[str, float]:
        rest = [c for c in classes if c not in overrides]
        rem = max(0.0, 1.0 - sum(overrides.values()))
        fill = rem / len(rest) if rest else 0.0
        out = {c: overrides.get(c, fill) for c in classes}
        return out

    cases: list[tuple[str, dict[str, float], bool, float | None, str, str]] = [
        (
            "1_sure_confident",
            make_probs({"corn___healthy": 0.94}),
            False,
            None,
            "SURE",
            "single_confident_match",
        ),
        (
            "2_possible_2class",
            make_probs({"corn___healthy": 0.45, "corn___leaf_blight": 0.45}),
            False,
            None,
            "POSSIBLE",
            "ambiguous_candidate_set",
        ),
        (
            "3_uniform_set_too_large",
            {c: 1.0 / len(classes) for c in classes},
            False,
            None,
            "CANNOT_TELL",
            "set_too_large",
        ),
        (
            "4_mismatch_overrides_set1",
            make_probs({"tomato___healthy": 0.94}),
            check_crop_mismatch(make_probs({"tomato___healthy": 0.94}), "corn"),
            None,
            "CANNOT_TELL",
            "crop_mismatch",
        ),
        (
            "5_mismatch_overrides_set2",
            make_probs({"tomato___healthy": 0.45, "tomato___blight": 0.45}),
            check_crop_mismatch(
                make_probs({"tomato___healthy": 0.45, "tomato___blight": 0.45}), "corn"
            ),
            None,
            "CANNOT_TELL",
            "crop_mismatch",
        ),
        (
            "6_set1_low_top_prob",
            make_probs({"corn___healthy": 0.55}),
            False,
            0.50,
            "CANNOT_TELL",
            "low_top_prob",
        ),
        (
            "7_empty_set",
            {c: 1.0 / len(classes) for c in classes},
            False,
            0.50,
            "CANNOT_TELL",
            "empty_set",
        ),
        (
            "8_near_uniform_wrong_crop_no_mismatch",
            make_probs({"tomato___healthy": 0.20}),
            check_crop_mismatch(make_probs({"tomato___healthy": 0.20}), "corn"),
            None,
            "CANNOT_TELL",
            "set_too_large",
        ),
    ]

    for name, probs, mismatch, custom_q, exp_code, exp_reason in cases:
        res = decide(probs, crop_mismatch=mismatch, q_hat=custom_q)
        assert res["code"] == exp_code, f"{name}: expected code {exp_code}, got {res}"
        assert res["reason"] == exp_reason, f"{name}: expected reason {exp_reason}, got {res}"
        if name == "8_near_uniform_wrong_crop_no_mismatch":
            assert mismatch is False
        print(
            f"  [OK] {name:<38} code={res['code']:<11} label='{res['label']}' "
            f"reason={res['reason']:<24} set_size={res['set_size']} mismatch={res['crop_mismatch']} "
            f"top_prob={res['top_prob']:.4f}"
        )

    print("\nAll 8 synthetic decision checks PASSED.")


def main() -> None:
    """CLI entrypoint for Stage 7.3 decision-engine smoke test."""
    parser = argparse.ArgumentParser(description="LeafSure AI decision engine (Stage 7.3).")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 8 synthetic decision-branch checks.",
    )
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test()
    else:
        parser.error("Provide --smoke-test.")


if __name__ == "__main__":
    main()
