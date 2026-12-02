"""Estimate sample sizes and the chance of observing no passing designs."""

from __future__ import annotations

import math


def rule_of_three(n):
    """95% upper bound on p given zero successes in n trials."""
    return 3.0 / n if n else 1.0


def p_zero(p, n):
    """Probability of observing zero successes if the true rate is p."""
    return (1.0 - p) ** n


def n_required(p, confidence=0.95):
    """Trials needed for a `confidence` chance of at least one success at rate p."""
    if p <= 0:
        return math.inf
    return math.ceil(math.log(1 - confidence) / math.log(1 - p))


def effective_n(n_backbones, n_sequences):
    """Count shared backbones conservatively when estimating the pass-rate bound."""
    return min(n_backbones, n_sequences)


def plan(n_backbones, n_sequences, detectable_rates=(0.001, 0.005, 0.01, 0.02)):
    """Human-readable power statement. Print it before the run, keep it after."""
    eff = effective_n(n_backbones, n_sequences)
    out = [
        f"planned: {n_backbones} backbones x "
        f"{n_sequences // n_backbones if n_backbones else 0} sequences = {n_sequences} designs",
        f"effective n for a pass-rate bound: {eff} (the backbone is the design unit)",
        "",
        f"if this returns zero, the 95% upper bound on the true pass rate is "
        f"{rule_of_three(eff):.1%}",
        "",
        "probability of seeing zero, by true rate:",
    ]
    for p in detectable_rates:
        out.append(f"  p = {p:<7.3%}  ->  {p_zero(p, n_sequences):>5.0%} chance of zero "
                   f"(at n={n_sequences} sequences)")
    out += ["", "designs needed for a 95% chance of at least one pass:"]
    for p in detectable_rates:
        out.append(f"  p = {p:<7.3%}  ->  {n_required(p):>6,} designs")
    out += [
        "",
        "With zero passes, report the sample size and the estimated upper bound.",
    ]
    return "\n".join(out)
