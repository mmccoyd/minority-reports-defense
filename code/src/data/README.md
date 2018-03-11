# Data Module

All access to datasets: metadata, randomized generators for train/validation.

The module gives you a dataset object,
  given a store_name and optional dataset_name.
```python
import data
dataset = data.factory('some_dir', data.DEFAULT_DATASET, trim=700)  # new
dataset = data.restore('some_dir')  # existing
```

The dataset object holds: name, shape, num_labels, numpy record array dtype.
You can get a new randomized generator factory, or reload a previous one.
Each generator factory has a different order of the data,
  so a separate generator facory is needed for each experiment repetition.
```python
_, _, _, _ = dataset.name, dataset.shape, dataset.num_labels, dataset.rec_dtype
gen_fact = dataset.new_gen_factory(rep)  # randomizing data
gen_fact = dataset.load_gen_factory(rep) # reloading prior randomization
```

The generator factory gives you train or validation data as numpy record array
  or as generators, tuple or list, as expected by Keras.
```python
train = gen_fact.get_data()  # as numpy record array
for i in range(10):
  print(train.id[i], train.trueLab[i], train.image[i][9, 0:10, 0])
valid = gen_fact.get_data(from_train=False)  # as record array
gen, num_batches = gen_fact.gen(), gen_fact.train_batches  # as generator
gen, num_batches = gen_fact.gen(from_train=False), gen_fact.valid_batches
```

Example test code is also in data.test.api_test.py

## Modules

\__init__.py: top level access via two methods each returning a dataset:
  * factory('MNIST', 'store_name')
  * restore('store_name')

dataset.py:
  encapsulates dataset info and creates randomized generators factories
  also store and restore that data from disk.
  That restore is from restore() method below.

generator.py:
  Generator factory
	gives train(), valid() generators
  returned from dataset for use in each new experiment trial.

generatordir.py:
  returned from dataset for attack images stored on disk

set_mnist.py, set_tinymnist.py, set_gtsrb.py:
 Data image shape, numbers, record types. Feeds meta data provided by dataset.

util.py:
  image conversion to float, image print helpers, save/read png.
