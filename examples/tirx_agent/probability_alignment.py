"""Experimental error budget for the bounded, single-update study.

These are engineering limits, not a proof of on-policy equivalence. Callers
must separately verify checkpoint identity, masks, context coverage and the
training implementation. Original behavior log probabilities remain immutable.
"""

import math


# The strict per-context and per-episode budget: computed and recorded as a diagnostic only. The
# admission decision is one_step.ALIGNMENT_POLICY's batch check.
POLICY = {
    "version": "bounded-one-update-v1",
    "mean_absolute_ratio_error_max": 0.02,
    "outside_20_percent_fraction_max": 0.005,
    "ratio_min": 0.5,
    "ratio_max": 2.0,
}


def _check_recipe(report, recipe):
    """The capture must have run the training engines' inference recipe (rollout_recipe.py)."""
    from examples.tirx_agent.rollout_recipe import DEFAULT, capture_recipe
    try:
        captured = capture_recipe(report)
    except ValueError as error:
        raise ValueError('Replay configuration does not match the training recipe') from error
    if captured != (recipe or DEFAULT):
        raise ValueError(f'Replay configuration does not match the training recipe: {captured} != {recipe or DEFAULT}')


def _check_batch_alignment(report):
    """The batch verdict (one_step.batch_alignment_decision) admits. Reports written before the
    rename hold it under 'trial', with 'version' and 'guard_masks' in its policy; those keys are
    ignored, so a verdict with the same thresholds is accepted."""
    from examples.tirx_agent.one_step import ALIGNMENT_POLICY

    verdict = report.get('batch_alignment') or report.get('trial') or {}
    thresholds = {k: v for k, v in verdict.get('policy', {}).items() if k not in ('version', 'guard_masks')}
    if thresholds != ALIGNMENT_POLICY or verdict.get('status') != 'within_budget':
        raise ValueError('The replay did not pass the batch alignment check')


def _check_capture_and_alignment(report):
    """The capture finished its episode without an infrastructure error; the batch verdict admits."""
    if report.get('capture_episode_interrupted') is not False:
        raise ValueError('Interrupted replay: capture_episode_interrupted')
    if report.get('capture_infrastructure_error') is not None:
        raise ValueError('Replay had an infrastructure error')
    _check_batch_alignment(report)


def validate_broad_report(report, checkpoint, recipe=None):
    """Only a complete replay of the trainable configuration admits a cohort.

    recipe: the training engines' {'name', 'tp_size'} (rollout_recipe.training_recipe); default
    deterministic-v0 at TP1. The batch alignment verdict admits; the strict per-context report
    stays recorded as a diagnostic.
    """
    if (report.get('status') != 'passed' or report.get('alignment_policy') != POLICY
            or report.get('coverage_complete') is not True or len(report.get('contexts', [])) != 3
            or report.get('checkpoint') != checkpoint):
        raise ValueError('Require complete replay with the current policy and checkpoint')
    _check_recipe(report, recipe)
    if report.get('qwen_gdn_backend') != 'fla':
        raise ValueError('Replay configuration does not match the training recipe')
    _check_capture_and_alignment(report)


def validate_pithtrain_broad_report(report, checkpoint, layout, recipe=None):
    """The PithTrain arm's admission: a complete replay by frozen PithTrain in the training layout.

    The Megatron-only GDN backend field of validate_broad_report does not exist for this trainer.
    The batch alignment verdict admits, as there.
    """
    if (report.get('status') != 'passed' or report.get('coverage_complete') is not True
            or len(report.get('contexts', [])) != 3 or report.get('checkpoint') != checkpoint
            or report.get('trainer') != 'pithtrain'):
        raise ValueError('Require a complete PithTrain replay with the current checkpoint')
    if {k: report.get('layout', {}).get(k) for k in ('pp', 'cp')} != layout:
        raise ValueError(f'Replay layout {report.get("layout")} does not match training {layout}')
    _check_recipe(report, recipe)
    _check_capture_and_alignment(report)


def alignment_report(trainer, behavior):
    """Score action tokens of one context; never include masked observations.

    Unit-advantage surrogate sensitivities use both signs because diagnostic
    traces have no rewards. They are not the loss of the configured trainer,
    which uses trainer-side old probabilities, or a parameter-gradient bound.
    """
    if len(trainer) != len(behavior) or not trainer:
        raise ValueError("Expected equal, nonempty action probability vectors")
    if any(not math.isfinite(x) or x > 0 for x in (*trainer, *behavior)):
        raise ValueError("Expected finite, nonpositive log probabilities")
    delta = [a - b for a, b in zip(trainer, behavior, strict=True)]
    if any(x > 700 for x in delta):
        raise ValueError("Probability ratio overflow")
    ratios = [math.exp(x) for x in delta]
    n = len(ratios)
    mean_abs = math.fsum(abs(r - 1) for r in ratios) / n
    outside = sum(r < 0.8 or r > 1.2 for r in ratios)
    failures = []
    if mean_abs > POLICY["mean_absolute_ratio_error_max"]:
        failures.append("mean_absolute_ratio_error")
    if outside / n > POLICY["outside_20_percent_fraction_max"]:
        failures.append("outside_fraction")
    if min(ratios) < POLICY["ratio_min"] or max(ratios) > POLICY["ratio_max"]:
        failures.append("extreme_ratio")
    # Scale before squaring so diagnostic summaries cannot overflow.
    peak = max(ratios)
    scaled = [r / peak for r in ratios] if peak else [0.] * n
    ess = math.fsum(scaled) ** 2 / math.fsum(r*r for r in scaled) / n if any(scaled) else 0.
    return {
        "policy": POLICY.copy(), "status": "within_budget" if not failures else "outside_budget",
        "failures": failures, "action_tokens": n,
        "mean_absolute_ratio_error": mean_abs,
        "mean_signed_ratio_error": math.fsum(r - 1 for r in ratios) / n,
        "ratio_min": min(ratios), "ratio_max": max(ratios),
        "outside_20_percent": outside, "outside_20_percent_fraction": outside / n,
        "empirical_importance_ess_fraction": ess,
        "mean_absolute_probability_error": math.fsum(abs(math.exp(a)-math.exp(b))
            for a, b in zip(trainer, behavior, strict=True)) / n,
        "mean_absolute_logprob_error": math.fsum(abs(x) for x in delta) / n,
        "unit_positive_advantage_surrogate_shift": 1 - math.fsum(min(r, 1.2) for r in ratios) / n,
        "unit_negative_advantage_surrogate_shift": math.fsum(max(r, 0.8) for r in ratios) / n - 1,
        "limitation": "Sampled-token diagnostics only; not full-distribution KL or a training admission decision",
    }
