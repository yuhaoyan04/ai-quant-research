import pytest


from solver_review_v79 import audit


def test_v78_weight_solver_matches_independent_convex_oracle():
    result = audit()
    assert result['status'] == 'PASS'
    assert result['oracle_minus_production'] <= 2e-7
    assert result['weight_sum'] == pytest.approx(1.0, abs=1e-8)
    assert result['max_weight'] <= 0.03 + 1e-8
    assert result['portfolio_beta'] <= 0.65 + 1e-7
