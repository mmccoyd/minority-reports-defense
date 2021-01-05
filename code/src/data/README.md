# Data module

Provides data preprocessing in TFDS like interface:

- accepts preprocessing function to normalize pixels,
- squares images,
- resizes to requested size,
- caches, shuffles, batches and prefetches,
- provides any of ten 90/10 train/validation splits,
- saves dataset name to disk, creates disk context for later results.


# Usage

```
# Setup location to store things using this data setup, such as models.
cfg = SimpleNamespace(data_savedir='data_wed_215pm')
_builder = data.builder('mnist', 28, cfg) #  stores config to disk, symlinks.

# Use that data setup and location
cfg = SimpleNamespace(data_savedir_lnk='data_base')
builder = data.builder('mnist', 28, cfg, existing=True) # uses existing dir
info = builder.info

pre_proc = lambda img, lab: (img / 255, lab)
train_ds = builder.as_dataset(rep=0, batch_size=20, pre_proc=pre_proc)['train']
```
