# search

## Overview

What is explored and which methods explore it. Search methods are an interface with a registry, so a new one is
selectable from a configuration as soon as it is registered.

## Components

| Component | Responsibility |
| --------- | -------------- |
| [space.py](space.py) | `SearchSpace`: reads definitions from a config tree and writes values into a config |
| [method.py](method.py) | `SearchMethod`: interface of the algorithm deciding which combinations are tried, and `search_method_registry`: its registry |
| [method_config.py](method_config.py) | `SearchMethodConfig`: a search method and its parameters, as written in a config section |
| [methods/](methods/README.md) | Concrete search methods |
