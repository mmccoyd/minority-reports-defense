# Defended Model

Model : img -> (softmax, attack conf)


Models predict on data with sparsity patch, or rarely without one.

Models imputs are image and sparsity.

ModelStore stores model weights and meta data.
* Create with location and meta data
* Retrieve with location

Meta data:
* Data set name
* Obscure area size
* Epochs
* Repeats of training experiment


Stores log of training.

# Creates

<store_base>/
  - model.conf: dataset, repeats, epochs, obscure
	- model_cnn.conf: shape, model name
	- models[0..n]
	  * model_occlude_trained

# Details

## Internal creation path
* Client creates model.ModelStore, with experiment details.
* Store loads client model class module and class
   with repetion weights.

## Modules

\__init__:
* exposes ModelStore class


```python
import model

# Get model store. Save args if new.
store = model.ModelStore('experiment-path', 'MNIST')  # if new
store = model.ModelStore('experiment-path')           # if already exists
store.saveparams(args.obscure, args.repeats, args.epochs)

for rep in [0, 1, 2]:
  # Get blank XxxCNN model
  # to start new experiment trial or load existing models weights
  cnn_logit = modelstore.getblankmodel()

  models_reps_dir = modelstore.create_repetition(rep)
  ... # connect cnn up

  # Train on random occludes,then save
  ...
  modelstore.save_model()

  ...

  # Use earlier trained models


```

## External imports

util.tensor by models: mnist, pred, tiny  for LayerImgToStr
data.set_X  by models: mnist, pred, tiny
data        by model_gtsrb
config      by model_gtsrb

## Internal Tests

None.