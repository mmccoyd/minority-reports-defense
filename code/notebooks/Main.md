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
cfg.update()
main.main(cfg)
```

# Try profiling

```python
pip list

```

```python
pip install -U tensorboard_plugin_profile
```

```python
pip install -U tensorboard_plugin_profile
```

```python
!kill 
```

```python
!ls ../../results
```

```python
# Load the TensorBoard notebook extension.
%load_ext tensorboard
```

```python
from tensorboard import notebook
notebook.list() # View open TensorBoard instances
```

```python
notebook.display(height=100) 
```

```python
# Launch TensorBoard and navigate to the Profile tab to view performance profile
%tensorboard --logdir ../../results/logs
```

```python

```

```python

```
