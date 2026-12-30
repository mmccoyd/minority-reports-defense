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

# Building preprocessing by passable operations

```python
# Change to our code
import os
os.chdir('/tf/code/src') # for data and python paths
import types # SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import PIL
from skimage import transform, util
import tensorflow as tf
import tensorflow.math
from tensorflow.keras import layers, Sequential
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
def show_dataset(dataset, rows=1, cols=4):
    """Show row of images from a dataset."""
    plt.figure()
    for i, image in enumerate(dataset.take(rows * cols)):
        plt.subplot(rows, cols, i + 1)
        plt.title(f'{image.shape[:2]}')
        plt.imshow(image)
```

```python
def show_array(images):
    """Show np.ndarray images in a row."""
    plt.figure()
    for i, image in enumerate(images):
        plt.subplot(1, 4, i + 1)
        plt.title(f'{image.shape[:2]}')
        plt.imshow(image)
```

```python
raw_img_ds = builder._raw_as_dataset()['train'].map(lambda img, lab: img).take(4)
show_dataset(raw_img_ds)
```

```python
raw_img_itr = raw_img_ds.as_numpy_iterator()
show_array(raw_img_itr)
```

```python
def show_array_itr(images_itr):
    """Show np.ndarray images in a row."""
    plt.figure()
    i = 0
    for image in images_itr:
        i += 1
        plt.subplot(1, 4, i)
        plt.title(f'{image.shape[:2]}')
        plt.imshow(image)
def show_img_np(image: np.ndarray):
    plt.figure()
    plt.title(f'{image.shape[:2]}')
    plt.imshow(image)
```

```python

```

```python

```

```python
raw_img_itr = raw_img_ds.as_numpy_iterator()
square_itr = (op_resize_crop(img) for img in raw_img_itr)

show_array_itr(square_itr)
```

# DataBuilder -> layer -> square

```python
#raw_img_ds = builder._raw_as_dataset()['train'].map(lambda img, lab: img).ta

ds_float = builder._float_as_dataset()['train'].map(lambda img, lab: img).take(4)
show_dataset(ds_float)
```

```python
#model_crop = Sequential(layers.Lambda(op_resize_crop))
model_crop = Sequential(layers.Lambda(data.builder_tfds.op_resize_crop))
```

```python
ten_square = model_crop(ds_float)
print(type(ten_square), ten_square.shape)
```

# Fail: From DataBuilder -> square

```python
ds_square = builder._square_as_dataset()['train']
```

```python
raw_img_ds = foo.map(lambda img, lab: img).take(4)
print(raw_img_ds)
for img in raw_img_ds.as_numpy_iterator():
    print(img)
```

# Old

```python
size = 218
def resize_crop(image):
    img = PIL.Image.fromarray(image)
    width, height = img.size
    offset_width = 0
    offset_height = 0
    if width < height: # tall: width -> size
        ratio = size / width
        height = int(height * ratio)
        width = size
        offset_height = (height - size) // 2
    elif height < width: # wide: height -> size
        ratio = size / height
        height = size
        width = int(width * ratio)
        offset_width = (width - size) // 2
    else: # square
        height = size
        width = size
    img = transform.resize(img, (width, height), order=2)
    img = transform.crop(img, 
                         ((offset_width, offset_width), (offset_height, offset_height)))
    #img = img.crop((offset_width, offset_height, 
    #               offset_width + size,
    #               offset_height + size))
    return img    
```

```python

```
