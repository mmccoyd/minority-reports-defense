# Data module

Provides a DatasetBuilder with extra features.

- Produces and stores an image index randomization for each rep in cfg.
- 

# Usage

* data2.main.main(cfg) stores randomizations to disk, symlinks. Or run main.py.
* Later: builder = data2.get_builder(cfg, existing=True)

```
builder = data2.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                            sparse=DATA_SPARSE)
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
  - Also saves/restores permutations, but does not care about ratio

* DatasetBuilderSparse
  - Also feeds sparse array with the images
