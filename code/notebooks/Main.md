---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.2'
      jupytext_version: 1.4.2
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

- Train models


## Setup Notebook

```python
import os
os.chdir('/tf/code/src') # for data and python paths

from config import cfg
import main  # Minority Reports entry point
```

## Train models

```python
main.main(cfg)
```
