# Data module

Provides DatasetBuilders with extra features.

Usage:

```
builder = data2.get_builder(cfg)
builder = data2.get_builder(cfg, existing=True, train_ratio=0.8)

info = builder.info
train_ds = builder.as_dataset(rep=2, augment=False)['train']
```

This returns a DatasetBuilderSparse.

It, and the below, roughly mirror tfds.DatasetBuilder but adding the above.

Otherwise, create one of these based on need:
* DatasetBuilder
	- Augments training images
	- Permutations of train/validation differ for repetitions [0..]
	- Split ratio of train/validation
	- Datasets of train/validation/test
* DatasetBuilderSave
  - Also saves/restores permutations
* DatasetBuilderSparse
  - Also feeds sparse array with the images
