---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.2'
      jupytext_version: 1.5.2
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

Check that these are as we expect:
- DataBuilder's raw and squared output
- Series of preprocessing steps

```python
# Change to our code
import os
os.chdir('/tf/code/src') # for data and python paths
import types # SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers.experimental import preprocessing
import tensorflow_datasets as tfds

mpl.rcParams['figure.figsize'] = (12, 6)

import data.builder_tfds

BATCH_SIZE = 4

# Simple config
cfg = types.SimpleNamespace(dataset='imagenette')

# Data source
builder = data.builder_tfds.DatasetBuilder(cfg)
```

```python
def show_dataset(dataset, rows, cols):
    """Show row of images from a dataset."""
    plt.figure()
    for i, (image, label) in enumerate(dataset.take(rows * cols)):
        plt.subplot(rows, cols, i + 1)
        plt.title(f'{label.numpy()}: {image.shape[:2]}')
        plt.imshow(image)
```

```python
def show_array(images):
    """Show images in a row."""
    plt.figure()
    for i, image in enumerate(images):
        plt.subplot(1, 4, i + 1)
        plt.title(f'{image.shape[:2]}')
        plt.imshow(image)
```

```python
def apply_show(layer, images):
    """Apply layer. Show array of images in a row, labeled with image size."""
    if layer:
        images = Sequential(layer)(images)
    plt.figure()
    for i, image in enumerate(images):
        plt.subplot(1, 4, i + 1)
        plt.title(f'{image.shape[:2]}')
        plt.imshow(image)
    return images
```

# Raw images
- What the DataBuilder gets from the file

```python
raw = builder._raw_as_dataset()['train'].take(4)
show_dataset(raw, 1, 4)
```

```python
raw_orig = raw.as_numpy_iterator().next()[0]
```

```python
show_array(raw_orig[np.newaxis, :30, :30])
```

```python
show_array(Sequential(preprocessing.RandomZoom((0.2, 0.2)))(raw_orig[np.newaxis])[:, :30, :30])
```

```python
show_array(Sequential(preprocessing.RandomZoom((0.2, 0.2)))(raw_orig[np.newaxis, 3:-2, 3:-2]))
```

## Squared images preproccessed for training
- DataBuilder supplies uniform sized square images
- We apply preprocessing steps
- There are dark edge artifacts from both the rotate and the zoom

```python
sized_ds = builder.as_dataset(0, BATCH_SIZE)['train']
```

```python
flip = preprocessing.RandomFlip("horizontal")
rot = preprocessing.RandomRotation((-0.02, 0.02))#, interpolation="nearest")
zoom = preprocessing.RandomZoom((-0.1, 0.1))#, interpolation="nearest")
crop = preprocessing.RandomCrop(224, 224)
```

```python
square_np = sized_ds.as_numpy_iterator().next()[0]
```

```python
show_array(square_np)
```

```python
flip_np = apply_show(flip, square_np)
```

```python
rot_np = apply_show(rot, flip_np)
```

```python
zoom_np = apply_show(zoom, rot_np)
```

```python
crop_np = apply_show(crop, zoom_np)
```

# Original, training and evaluation images
- evaluation is just original image scaled down __again__

```python
model_all = Sequential([flip, rot, zoom, crop])
```

```python
show_array(square_np)
show_array(model_all(square_np, training=True))
show_array(model_all(square_np, training=False))
```

```python

```
