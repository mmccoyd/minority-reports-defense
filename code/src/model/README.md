# Model

All access to models. To train and store, and to later retrieve.

## Modules

\__init__:
* getmodelstore provides model store


```python
import model

# Get a place to save models
modelstore = model.getmodelstore('experiment-path', 'MNIST')
modelstore.saveparams(args.obscure, args.repeats, args.epochs)

# Get blank model, start new experiment trial with it
cnn_logit = modelstore.getnewmodel()
models_reps_dir = modelstore.create_repetition(rep)
... # connect cnn up

# Train and save weights trained on an obscure area
cnn_logit.restore_initialweights()
...
modelstore.save_model(row=row, col=col, full_image=False)

...

# Use earlier trained models


```
