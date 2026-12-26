# config

## Overview

YAML presets holding every parameter at its default, mirroring the code: `search/methods/` and `pruning/methods/` hold
one preset per search and pruning method, each naming the method and its parameters and building `SearchMethodConfig`
or `PruningMethodConfig`. `settings/` holds one `OptimizerSettings` per usage mode. Objectives have no default, so the
settings presets name an example objective `value` to minimize, and `resumable` names an example study and database.
Copy a preset into an application config to change it.

## Components

| Component | Presets |
| --------- | ------- |
| [search/methods/](search/methods) | `grid`, `random`, `quasi_monte_carlo`, `tpe`, `gaussian_process`, `cma_es`, `genetic` |
| [pruning/methods/](pruning/methods) | `none`, `median`, `successive_halving`, `hyperband` |
| [settings/](settings) | `sampled`: TPE within a trial budget; `grid`: every combination; `resumable`: TPE resuming a study stored in SQLite |

## Examples

```yaml
optimizer:
  objectives:
    accuracy: {direction: maximize}
  search_method:
    method: tpe
    parameters: {startup_trial_count: 20}
  pruning_method:
    method: median
  n_trials: 200
```

```python
settings = DictConfigHandler(cfg).build_dataclass(OptimizerSettings, "optimizer")
```
