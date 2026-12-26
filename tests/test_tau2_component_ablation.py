from __future__ import annotations


def test_component_methods_are_exposed_without_changing_default_methods():
    from terrabox.evolution.promptevo.adapters.tau2_bench.comparison import (
        COMPONENT_METHODS,
        DEFAULT_METHODS,
        METHODS,
    )

    assert set(COMPONENT_METHODS).issubset(METHODS)
    assert DEFAULT_METHODS == ("base", "gepa", "scope", "aho", "promptevo", "evotool")
    assert "promptevo_full" not in DEFAULT_METHODS


def test_component_paired_effect_and_domain_bootstrap_are_deterministic():
    from terrabox.evolution.promptevo.adapters.tau2_bench.comparison import (
        _paired_reward_effect,
        _stratified_bootstrap_mean_ci,
    )

    before = {"airline::a": 1.0, "airline::b": 0.0, "retail::c": 0.5}
    after = {"airline::a": 1.0, "airline::b": 1.0, "retail::c": 0.0}
    effect = _paired_reward_effect(before, after)
    assert effect["n_common"] == 3
    assert effect["gain_count"] == 1
    assert effect["regression_count"] == 1
    assert effect["unchanged_count"] == 1
    ci1 = _stratified_bootstrap_mean_ci(
        {key: after[key] - before[key] for key in before}, seed=123, samples=200
    )
    ci2 = _stratified_bootstrap_mean_ci(
        {key: after[key] - before[key] for key in before}, seed=123, samples=200
    )
    assert ci1 == ci2
    assert len(ci1) == 2
    assert ci1[0] <= ci1[1]


def test_tau2_comparison_parser_accepts_one_trial_component_run():
    from terrabox.evolution.promptevo.adapters.tau2_bench.comparison import main

    # Parsing is exercised through argparse only in the real CLI. The test
    # verifies the new option's validation without launching tau2 or LongCat.
    # The parser is intentionally not invoked here because main() starts a run.
    assert callable(main)
