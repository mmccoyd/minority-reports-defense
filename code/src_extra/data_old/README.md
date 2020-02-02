# Data Module

* Create random data splits via main_data_prep.py
* Access data and labels, original or attack, via Dataset<Foo>
* Store how we used same data: trim, ratios, random order used.

Should not import other of our packages, to simplify circular dependencies. 

# External imports
- dataset_mnist_pred.py:import hinton_predict
- generatordir.py: from attack.util_attack import parse_file_name
- set_mnist_pred.py:import prediction
- set_mnist_pred.py:import attack

# Creates

<store_base>/
  - dataset.conf: name, num train/valid
	- dataset[0..n]: name, valid_start, random permutation


# Line art of access to classes

- dataset_gtsrb(store_base): load/new_get_factory() - set_gtsrb.load_data()
                                                    - generator_gtsrb
- dataset_mnist(store_base): 


# Package

Package creates/restores Dataset of MNIST|GTSRB|PRED with a store location.


# Dataset

* Provides general information
   (e.g. name, shape, number of labels, record data type).
* Allows setting experiment parameters
   (e.g. store location, trim, train/validation ration).
* Randomizes data order, for an experiment repetition, and later retrieves.
   Stores the randomized indices.

Datasets include MNIST, TINYMNIST, MNISTPRED, and GTSRB.

The module gives you a dataset object,
  given a store_name and optional dataset_name.
```python
import data
dataset = data.get_store('some_dir', data.DEFAULT_DATASET, trim=700)  # new
dataset = data.restore_store('some_dir')  # existing
```

The dataset object describes the conditions of your experiment.

- Class info: name, shape, num_labels, and numpy record array dtype
- Instance info: where it lives, how much you trimed down the size,
  and the train/validation split ratio you used.
	The instance info is about your experiment setup. 

```python
_, _, _, _ = dataset.name, dataset.shape, dataset.num_labels, dataset.rec_dtype
_, _, _ = dataset.store_base, dataset.num_train, dataset.train_ratio
```


# Generator

For each repetition of your experiment,
you create a new randomized generator factory.
Each generator factory has a different order of the data.
Later you can reload them.
```python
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

main_data_prep.py:
  Creates randomizations of train/validation for experiments

\__init__.py: top level access via two methods each returning a dataset:
  * get_store('MNIST', 'store_name')
  * restore_store('store_name')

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

set_Foo.py:
 Data image shape, numbers, record types. Feeds meta data provided by dataset.
 Foo is {mnist, tinymnist, gtsrb}

util.py:
  image conversion to float, image print helpers, save/read png.
