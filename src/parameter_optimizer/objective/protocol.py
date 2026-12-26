"""Objective: evaluates one configuration; expensive resources should be cached by the implementation between calls."""

from collections.abc import Mapping
from typing import Protocol

from .reporter import TrialReporter


class Objective[ConfigT](Protocol):
    """Evaluates one configuration; expensive resources should be cached by the implementation between calls."""

    def __call__(self, config: ConfigT, reporter: TrialReporter, /) -> float | Mapping[str, float]:
        """
        Score a configuration.

        Parameters
        ----------
        config : ConfigT
            Object built for this trial.
        reporter : TrialReporter
            Receives intermediate values; may be ignored when pruning is not used.

        Returns
        -------
        float | Mapping[str, float]
            Objective value, or a value for every objective name of the settings; a single value is accepted only with
            one objective.
        """
        ...
