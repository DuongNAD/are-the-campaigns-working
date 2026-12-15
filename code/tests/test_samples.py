"""Tier 2 regression: the deterministic engine must match all 37 worked samples.

docs/KE-HOACH.md section 5: allocations, unallocated budget, the pair list and every number
and status in decision_metrics_json. Any drop below 37/37 is a rollback.
"""

from evaluation.sample_regression import run


def test_all_37_samples_match():
    diffs = run()
    failures = {d.case_id: d.problems[:5] for d in diffs if not d.ok}
    assert len(diffs) == 37
    assert failures == {}
