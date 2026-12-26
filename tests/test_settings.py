from typing import cast

import pytest
from omegaconf import DictConfig, OmegaConf

from parameter_optimizer import (
    Direction,
    GridSearch,
    MedianPruning,
    NoPruning,
    ObjectiveSettings,
    OptimizerSettings,
    PruningMethodConfig,
    SearchMethodConfig,
    SuccessiveHalvingPruning,
    TpeSearch,
)

_MINIMIZE: dict[str, ObjectiveSettings] = {"value": ObjectiveSettings(direction=Direction.MINIMIZE)}


def test_builds_from_configuration() -> None:
    settings: OptimizerSettings = OptimizerSettings.from_config(
        {
            "objectives": {"accuracy": {"direction": "maximize"}},
            "search_method": {"method": "tpe"},
            "pruning_method": {"method": "successive_halving"},
            "n_trials": 10,
            "seed": 1,
        },
    )
    assert settings.objectives == {"accuracy": ObjectiveSettings(direction=Direction.MAXIMIZE)}
    assert settings.search_method.build() == TpeSearch()
    assert settings.pruning_method.build() == SuccessiveHalvingPruning()


def test_builds_parameters_of_the_methods_from_a_dict_config() -> None:
    config = OmegaConf.create(
        {
            "objectives": {"loss": {"direction": "minimize"}, "latency": {"direction": "minimize"}},
            "search_method": {"method": "tpe", "parameters": {"startup_trial_count": 3, "is_multivariate": True}},
            "n_trials": 10,
            "resume_ignored_paths": ["output_directory"],
        }
    )
    assert isinstance(config, DictConfig)
    settings: OptimizerSettings = OptimizerSettings.from_config(config)
    assert list(settings.objectives) == ["loss", "latency"]
    assert settings.search_method.build() == TpeSearch(startup_trial_count=3, is_multivariate=True)
    assert settings.pruning_method.build() == NoPruning()
    assert settings.resume_ignored_paths == ["output_directory"]


def test_builds_parameters_of_a_pruning_method() -> None:
    settings: OptimizerSettings = OptimizerSettings.from_config(
        {
            "objectives": {"value": {"direction": "minimize"}},
            "search_method": {"method": "grid"},
            "pruning_method": {"method": "median", "parameters": {"warmup_step_count": 2}},
        },
    )
    assert settings.pruning_method.build() == MedianPruning(warmup_step_count=2)


def test_method_configs_compare_by_the_methods_they_build() -> None:
    assert SearchMethodConfig(method="tpe") == SearchMethodConfig(method="tpe", parameters={"candidate_count": 24})
    assert SearchMethodConfig(method="tpe") != SearchMethodConfig(method="tpe", parameters={"candidate_count": 25})
    assert SearchMethodConfig.from_method(TpeSearch(startup_trial_count=3)) == SearchMethodConfig(
        method="tpe", parameters={"startup_trial_count": 3}
    )
    assert PruningMethodConfig.from_method(MedianPruning()).method == "median"


@pytest.mark.parametrize(
    "definition, error_type",
    [
        ({"method": "unknown"}, ValueError),
        ({"method": "tpe", "parameters": {"unknown": 1}}, ValueError),
        ({"method": "tpe", "parameters": {"startup_trial_count": -1}}, ValueError),
        ({"method": 3}, TypeError),
    ],
)
def test_method_configs_reject_invalid_definitions(definition: dict[str, object], error_type: type[Exception]) -> None:
    with pytest.raises(error_type):
        SearchMethodConfig(
            method=cast(str, definition["method"]),
            parameters=cast("dict[str, object | None]", definition.get("parameters", {})),
        )


@pytest.mark.parametrize(
    "overrides, error_type",
    [
        ({"objectives": {}}, ValueError),
        ({"objectives": {"value": {"direction": "sideways"}}}, ValueError),
        ({"n_trials": 0}, ValueError),
        ({"timeout_seconds": 0.0}, ValueError),
        ({"timeout_seconds": float("nan")}, ValueError),
        ({"timeout_seconds": float("inf")}, ValueError),
        ({"n_trials": 1, "seed": -1}, ValueError),
        ({"n_trials": 1, "seed": 2**32}, ValueError),
        ({"n_trials": 1, "n_jobs": 0}, ValueError),
        ({"n_trials": 1, "n_jobs": -2}, ValueError),
        ({"n_trials": 1, "storage_url": "sqlite:///study.db"}, ValueError),
        ({"n_trials": 1, "storage": "sqlite:///study.db"}, ValueError),
        (
            {
                "n_trials": 1,
                "objectives": {"a": {"direction": "minimize"}, "b": {"direction": "minimize"}},
                "pruning_method": {"method": "median"},
            },
            ValueError,
        ),
        ({"n_trials": 1.5}, ValueError),
        ({"n_trials": 1, "is_probing_enabled": 1}, TypeError),
    ],
)
def test_rejects_invalid_values(overrides: dict[str, object], error_type: type[Exception]) -> None:
    with pytest.raises(error_type):
        OptimizerSettings.from_config(
            {"objectives": {"value": {"direction": "minimize"}}, "search_method": {"method": "tpe"}, **overrides}
        )


def test_only_grid_may_omit_trial_limits() -> None:
    grid: SearchMethodConfig = SearchMethodConfig.from_method(GridSearch())
    tpe: SearchMethodConfig = SearchMethodConfig.from_method(TpeSearch())
    assert OptimizerSettings(objectives=_MINIMIZE, search_method=grid).n_trials is None
    with pytest.raises(ValueError, match="tpe requires n_trials or timeout_seconds"):
        OptimizerSettings(objectives=_MINIMIZE, search_method=tpe)
    assert OptimizerSettings(objectives=_MINIMIZE, search_method=tpe, timeout_seconds=1.0)


def test_seed_of_a_resumed_run_moves_on_and_wraps() -> None:
    settings: OptimizerSettings = OptimizerSettings(
        objectives=_MINIMIZE, search_method=SearchMethodConfig(method="grid"), seed=2**32 - 1
    )
    assert settings.seed_after(0) == 2**32 - 1
    assert settings.seed_after(1) == 0
