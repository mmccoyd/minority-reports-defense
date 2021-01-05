# Data module

Provides data preprocessing in TFDS like interface:

- accepts preprocessing function to normalize pixels,
- squares images,
- resizes to requested size,
- caches, shuffles, batches and prefetches,
- provides any of ten 90/10 train/validation splits,
- saves dataset name to disk.


# Usage


* Later: builder = data.builder('mnist', image_size=18, existing=True)

```
cfg = SimpleNamespace(data_savedir='foo')

app.data_prep.main(cfg)  #  stores config to disk, symlinks. Or run main.py.




builder = data.builder('mnist', image_size=18, cfg, existing=True)
                       
info = builder.info
train_ds = builder.as_dataset(rep=0, batch_size=20)['train']
```


This returns a DatasetBuilder.

It, and the below, roughly mirror tfds.DatasetBuilder but adding the above.

Otherwise, create one of these based on need:

* DatasetBuilder

* DatasetBuilderSave
  - Also saves config

