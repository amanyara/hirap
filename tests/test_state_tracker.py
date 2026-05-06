"""Tests for cognitive state tracker."""

import pytest

from hirap.models.state_tracker import CognitiveState, CognitiveStateTracker


class TestCognitiveState:
    def test_init(self):
        state = CognitiveState(query="What is X?")
        assert state.uncertainty == 1.0
        assert state.consistency == 1.0
        assert state.budget_remaining == 5
        assert state.evidence == []
        assert state.step == 0

    def test_to_prompt_prefix(self):
        state = CognitiveState(
            query="test",
            uncertainty=0.8,
            consistency=0.5,
            budget_remaining=3,
            budget_total=5,
            current_strategy="multi_hop",
        )
        prefix = state.to_prompt_prefix()
        assert "[STATE]" in prefix
        assert "[/STATE]" in prefix
        assert "uncertainty=high" in prefix
        assert "consistency=mixed" in prefix
        assert "budget=3/5" in prefix
        assert "strategy=multi_hop" in prefix


class TestStateTracker:
    def test_init_state(self):
        tracker = CognitiveStateTracker(budget=5, device="cpu")
        state = tracker.init_state("What is the capital of France?")
        assert state.query == "What is the capital of France?"
        assert state.budget_remaining == 5
        assert state.uncertainty == 1.0

    def test_compute_uncertainty_identical(self):
        tracker = CognitiveStateTracker(device="cpu")
        u = tracker.compute_uncertainty(["Paris", "Paris", "Paris"])
        assert u < 0.1  # high agreement → low uncertainty

    def test_compute_uncertainty_diverse(self):
        tracker = CognitiveStateTracker(device="cpu")
        u = tracker.compute_uncertainty(["Paris", "London", "Berlin"])
        assert u > 0.5  # low agreement → high uncertainty

    def test_budget_exhausted(self):
        tracker = CognitiveStateTracker(budget=5, device="cpu")
        state = CognitiveState(query="test", budget_remaining=0, budget_total=5)
        assert tracker.is_budget_exhausted(state)

    def test_should_resolve(self):
        tracker = CognitiveStateTracker(consistency_threshold=-0.1, device="cpu")
        state = CognitiveState(query="test", consistency=-0.3)
        assert tracker.should_resolve(state)

        state.consistency = 0.5
        assert not tracker.should_resolve(state)
