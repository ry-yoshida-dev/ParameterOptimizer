# grid

## Overview

Grid search: every combination of the enumerable parameters, with failed points retried when a study is resumed.

## Components

| Component | Responsibility |
| --------- | -------------- |
| [method.py](method.py) | `GridSearch`: the search method |
| [resumable_sampler.py](resumable_sampler.py) | `ResumableGridSampler`: grid sampler retrying failed points on resume |
