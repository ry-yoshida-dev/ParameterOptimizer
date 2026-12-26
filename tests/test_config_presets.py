from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from parameter_optimizer import (
    CmaEsSearch,
    Direction,
    GaussianProcessSearch,
    GeneticSearch,
    GridSearch,
    HyperbandPruning,
    MedianPruning,
    NoPruning,
    ObjectiveSettings,
    OptimizerSettings,
    PruningMethod,
    PruningMethodConfig,
    QuasiMonteCarloSearch,
    RandomSearch,
    SearchMethod,
    SearchMethodConfig,
    SuccessiveHalvingPruning,
    TpeSearch,
)

_CONFIG: Traversable = files("parameter_optimizer") / "config"
_SEARCH_METHODS: dict[str, SearchMethod] = {
    "grid": GridSearch(),
    "random": RandomSearch(),
    "quasi_monte_carlo": QuasiMonteCarloSearch(),
    "tpe": TpeSearch(),
    "gaussian_process": GaussianProcessSearch(),
    "cma_es": CmaEsSearch(),
    "genetic": GeneticSearch(),
}
_PRUNING_METHODS: dict[str, PruningMethod] = {
    "none": NoPruning(),
    "median": MedianPruning(),
    "successive_halving": SuccessiveHalvingPruning(),
    "hyperband": HyperbandPruning(),
}
_MINIMIZE: dict[str, ObjectiveSettings] = {"value": ObjectiveSettings(direction=Direction.MINIMIZE)}
_SETTINGS: dict[str, OptimizerSettings] = {
    "sampled": OptimizerSettings(
        objectives=_MINIMIZE, search_method=SearchMethodConfig.from_method(TpeSearch()), n_trials=100
    ),
    "grid": OptimizerSettings(objectives=_MINIMIZE, search_method=SearchMethodConfig.from_method(GridSearch())),
    "resumable": OptimizerSettings(
        objectives=_MINIMIZE,
        search_method=SearchMethodConfig.from_method(TpeSearch()),
        n_trials=100,
        study_name="study",
        storage_url="sqlite:///study.db",
    ),
}


def _section(preset: Traversable) -> DictConfig:
    config = OmegaConf.create({"section": OmegaConf.create(preset.read_text())})
    assert isinstance(config, DictConfig)
    return config


def _preset_names(directory: Traversable) -> list[str]:
    return sorted(preset.name.removesuffix(".yaml") for preset in directory.iterdir() if preset.name.endswith(".yaml"))


def test_every_search_method_has_a_preset() -> None:
    assert _preset_names(_CONFIG / "search" / "methods") == sorted(_SEARCH_METHODS)


@pytest.mark.parametrize("name", sorted(_SEARCH_METHODS))
def test_search_method_presets_hold_the_defaults(name: str) -> None:
    preset: Traversable = _CONFIG / "search" / "methods" / f"{name}.yaml"
    config: SearchMethodConfig = DictConfigHandler(_section(preset)).build_dataclass(SearchMethodConfig, "section")
    assert config.build() == _SEARCH_METHODS[name]
    assert set(config.parameters) == set(SearchMethodConfig.from_method(_SEARCH_METHODS[name]).parameters)


def test_every_pruning_method_has_a_preset() -> None:
    assert _preset_names(_CONFIG / "pruning" / "methods") == sorted(_PRUNING_METHODS)


@pytest.mark.parametrize("name", sorted(_PRUNING_METHODS))
def test_pruning_method_presets_hold_the_defaults(name: str) -> None:
    preset: Traversable = _CONFIG / "pruning" / "methods" / f"{name}.yaml"
    config: PruningMethodConfig = DictConfigHandler(_section(preset)).build_dataclass(PruningMethodConfig, "section")
    assert config.build() == _PRUNING_METHODS[name]
    assert set(config.parameters) == set(PruningMethodConfig.from_method(_PRUNING_METHODS[name]).parameters)


def test_every_settings_preset_is_listed() -> None:
    assert _preset_names(_CONFIG / "settings") == sorted(_SETTINGS)


@pytest.mark.parametrize("name", sorted(_SETTINGS))
def test_settings_presets_hold_the_defaults(name: str) -> None:
    preset: Traversable = _CONFIG / "settings" / f"{name}.yaml"
    settings: OptimizerSettings = DictConfigHandler(_section(preset)).build_dataclass(OptimizerSettings, "section")
    assert settings == _SETTINGS[name]
