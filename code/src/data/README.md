# Data

All access to datasets: metadata, randomized generators for train/validation.

## Modules

mnist.py, tinymnist.py, gtsrb.py:
 Data image shape, numbers, record types

dataset.py:
 encapsulates dataset info and creates randomized generators factories
  also store and restore that data from disk.
  That restore is from restore() method below.

generator.py:
  returned from dataset for use in each new experiment trial.

generatordir.py:
  returned from dataset for attack images stored on disk

util.py:
  provides some nice conversion to float, print helpers, save/read png.

## Usage

```
import data

dataset = data.factory('MNIST', 'exper2_dir')

# Use dataset meta data
foo = Foo(dataset.shape, dataset.num_labels)
print('data is', dataset.name, dataset.num_train, dataset.train_ratio)

# Use randomized data in a few repeats of experiment training
for rep in repeats:
  gen_fact = dataset.new_gen_factory(rep)  # New randomized data ordering
  foo.train(gen_fact.train(), gen_fact.train_batches)

...

# Later, examine same data order/split used in earlier experiment repeats
dataset = data.restore('exper2_dir')
bar = ...
for rep in repeats:
  gen_fact = dataset.load_gen_factory(rep)
  bar.validate(gen_fact.valid(), gen_fact.valid_batches)
  ...
  bar.test(gen_fact.test(), gen_fact.test_batches)
```
