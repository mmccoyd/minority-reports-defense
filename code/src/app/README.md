# Applications

Entry points into code and glue classes that connect parts and store data.

The main entry point is ../main.py.
But here are entry points it calls for each phase.



# Old notes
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


# Model Store use

```python
import model

# Get model store. Save args if new.
store = app.ModelStore('experiment-path', 'MNIST')  # if new
store = app.ModelStore('experiment-path')           # if already exists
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
