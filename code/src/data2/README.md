# Data module

Create one of these based on need:
* DatasetBuilder
	- Augments training images
	- Permutations of train/validation differ for repetitions [0..]
	- Split ratio of train/validation
	- Datasets of train/validation/test
* DatasetBuilderSave
  - Also saves/restores permutations
* DatasetBuilderSparse
  - Also feeds sparse array with the images

They roughly mirror tfds.DatasetBuilder but adding the above.
