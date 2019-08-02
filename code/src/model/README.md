# Model

Models predict on data with, or without, a sparsity patch.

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
	  * model_all_pixel
	  * model_occlude


# Details

## Internal creation path
* __init__.py creates ModelStore, with experiment details.
* Store calls factory.py for instange of XxxCNN from model_xx.py,
   with repetion weights.

## Modules

\__init__:
* getmodelstore provides model store


```python
import model 

# Get model store. Save args if new.
store = model.getmodelstore('experiment-path', 'MNIST')  # if new
store = model.getmodelstore('experiment-path')           # if already exists
store.saveparams(args.obscure, args.repeats, args.epochs)

# Get blank XxxCNN model
# to start new experiment trial or load existing models weights
cnn_logit = modelstore.getblankmodel()

models_reps_dir = modelstore.create_repetition(rep)
... # connect cnn up

# Train and save weights trained on an obscure area
cnn_logit.restore_initialweights()
...
modelstore.save_model(row=row, col=col, full_image=False)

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