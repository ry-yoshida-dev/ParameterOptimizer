# pruning

## Overview

Rules stopping unpromising trials early from the values an objective reports. Pruning methods are an interface with a
registry, so a new one is selectable from a configuration as soon as it is registered.

## Components

| Component | Responsibility |
| --------- | -------------- |
| [method.py](method.py) | `PruningMethod`: interface of the rule, and `pruning_method_registry`: its registry |
| [method_config.py](method_config.py) | `PruningMethodConfig`: a pruning method and its parameters, as written in a config section |
| [methods/](methods/README.md) | Concrete pruning methods |
