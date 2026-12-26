from collections.abc import Callable
from typing import cast

import pytest

from parameter_optimizer import HyperbandPruning, MedianPruning, PruningMethod, SuccessiveHalvingPruning


@pytest.mark.parametrize(
    "build, error_type",
    [
        (lambda: MedianPruning(startup_trial_count=-1), ValueError),
        (lambda: MedianPruning(warmup_step_count=-1), ValueError),
        (lambda: MedianPruning(step_interval=0), ValueError),
        (lambda: MedianPruning(step_interval=cast(int, True)), TypeError),
        (lambda: SuccessiveHalvingPruning(min_resource=0), ValueError),
        (lambda: SuccessiveHalvingPruning(reduction_factor=1), ValueError),
        (lambda: SuccessiveHalvingPruning(min_early_stopping_rate=-1), ValueError),
        (lambda: HyperbandPruning(min_resource=0), ValueError),
        (lambda: HyperbandPruning(min_resource=3, max_resource=3), ValueError),
        (lambda: HyperbandPruning(reduction_factor=cast(int, 1.5)), TypeError),
    ],
)
def test_methods_reject_invalid_options(build: Callable[[], PruningMethod], error_type: type[Exception]) -> None:
    with pytest.raises(error_type):
        build()
