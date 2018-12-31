# Prediction package

Store or retrieve predictions, benign or attack, based on store_base. Make png.

Prediction is obscured grid softmaxes, all_pixel softmax, and image name.

PredStore() stores and retrieves predictions as np.ndarrays, by repetition.

PNG of one prediction is saved by hinton.grid_picture(...).
True and attack labels, and metric for display used must be supplied by caller.

For benign images, the predictions should be just the dataset validation images.
For attack images, the predictions should be all the dataset images.


Example
```
store = prediction.get_store(args.store_base)

# Create
with predstore.create_repetition(rep):
  predstore.save_pred(rep, all_pixel, grid)

# Retrieve
grid = predstore.get_pred(rep, prediction.Part.valid)
all_pixel = predstore.get_pred(rep, prediction.Part.whole, all_pixel=True)

# Save one picture (named by metric value...)
hinton.grid_picture(grid[1], all_pixel[1], 3, 'args data...', 'pic_dir', metric)
```

# Imports

Leaf src/config.py imported by grid_picture() for size of voting area.

# Implementation of store

prediction array stored on disk as numpy compressed array

