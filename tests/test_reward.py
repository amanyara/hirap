"""Tests for reward computation."""

import pytest

from hirap.models.reward import LagrangianConstraints


class TestLagrangianConstraints:
    def test_init(self):
        lc = LagrangianConstraints(budget_limit=5, latency_limit=8.0, token_limit=12000)
        assert lc.lambdas["retrieval_count"] == 0.0
        assert lc.limits["retrieval_count"] == 5.0

    def test_constraints_satisfied(self):
        lc = LagrangianConstraints(budget_limit=5)
        costs = {"retrieval_count": 3, "latency": 2.0, "token_consumption": 5000}
        assert lc.constraints_satisfied(costs)

    def test_constraints_violated(self):
        lc = LagrangianConstraints(budget_limit=5)
        costs = {"retrieval_count": 7, "latency": 2.0, "token_consumption": 5000}
        assert not lc.constraints_satisfied(costs)

    def test_update_multipliers_violation(self):
        lc = LagrangianConstraints(budget_limit=5, lambda_lr=0.01)
        # Batch exceeds budget
        batch_costs = {"retrieval_count": 7.0, "latency": 2.0, "token_consumption": 5000}
        lc.update_multipliers(batch_costs)
        assert lc.lambdas["retrieval_count"] > 0  # should increase

    def test_update_multipliers_satisfied(self):
        lc = LagrangianConstraints(budget_limit=5, lambda_lr=0.01)
        lc.lambdas["retrieval_count"] = 0.1
        # Batch within budget
        batch_costs = {"retrieval_count": 3.0, "latency": 2.0, "token_consumption": 5000}
        lc.update_multipliers(batch_costs)
        # λ should decrease (but clamp at 0)
        assert lc.lambdas["retrieval_count"] < 0.1

    def test_augmented_reward(self):
        lc = LagrangianConstraints(budget_limit=5)
        lc.lambdas["retrieval_count"] = 0.1
        costs = {"retrieval_count": 7, "latency": 2.0, "token_consumption": 5000}
        aug = lc.get_augmented_reward(reward=0.8, episode_costs=costs)
        # Should be less than raw reward due to violation penalty
        assert aug < 0.8
