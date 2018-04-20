# Model

All access to models. To train and store, and to later retrieve.

Helps store paramenters of:

* Training models: epochs
* Running experimnt: repeats
* Size of obscure area if used.

Stores model weights for each experiment.

Stores log of training.



## Modules

\__init__:
* getmodelstore provides model store


```python
import model

# Get connection to model store
modelstore = model.getmodelstore('experiment-path', 'MNIST')  # if new
modelstore = model.getmodelstore('experiment-path')  # if already exists

# Save args if new
modelstore.saveparams(args.obscure, args.repeats, args.epochs)

# Get blank model, to start new experiment trial or load existing models weights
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
