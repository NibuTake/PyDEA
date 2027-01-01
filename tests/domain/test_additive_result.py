import numpy as np

from Pyfrontier.domain import DMU, AdditiveResult

dmu = DMU(np.array([1, 2]), np.array([1]), id=0)


class TestAdditiveResult:
    def test_no_slack_is_efficient(self):
        x_slack = [0.0, 0.0]
        y_slack = [0.0]
        result = AdditiveResult(0.0, 1, dmu, x_slack, y_slack, [])
        assert result.is_efficient

    def test_positive_slack_is_inefficient(self):
        x_slack = [0.0, 0.0]
        y_slack = [0.1]
        result = AdditiveResult(0.0, 1, dmu, x_slack, y_slack, [])
        assert not result.is_efficient

    def test_target_applies_slacks_in_original_units(self):
        observed = DMU(np.array([4, 6]), np.array([2]), id=43, label="A")
        result = AdditiveResult(np.nan, 0, observed, [0.25, 1.5], [0.75], [0.0, 1.0])
        target = result.virtual_dmu

        np.testing.assert_array_equal(target.input, [3.75, 4.5])
        np.testing.assert_array_equal(target.output, [2.75])
        assert (target.id, target.label) == (43, "A")
        target.input[0] = 0
        target.output[0] = 0
        np.testing.assert_array_equal(observed.input, [4, 6])
        np.testing.assert_array_equal(observed.output, [2])
        np.testing.assert_array_equal(result.virtual_dmu.input, [3.75, 4.5])
        assert result.x_slack == [0.25, 1.5]
        assert result.y_slack == [0.75]

    def test_zero_slacks_return_an_independent_copy(self):
        observed = DMU(np.array([3.0]), np.array([1.0, 2.0]), id=11)
        result = AdditiveResult(np.nan, 0, observed, [0.0], [0.0, 0.0], [1.0])
        target = result.virtual_dmu
        assert (target.id, target.label) == (11, None)
        assert target is not observed
        for actual, original in [
            (target.input, observed.input),
            (target.output, observed.output),
        ]:
            np.testing.assert_array_equal(actual, original)
            assert not np.shares_memory(actual, original)
