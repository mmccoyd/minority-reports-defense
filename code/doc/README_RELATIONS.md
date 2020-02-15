# Module relationships

-1) extrenal package mods
- mods_keras: wrapper on keras mnist load data

0) Leaf packages with no external imports
- config.py: some defines, no imports
- util: helpers for tensors
- prediction: store and retrieve predictions, as np.ndarrays.
- forest:
- layer:

1-pred) imports predictions (for MNIST_PRED dataset)
- data: provides generators to access  MNIST|MNIST_PRED|GTSRB
    XXX imports:
		   gendir..: attack.util..
			 set_mnist_pred: prediction, attack, hinton_predict, 
			 set_mnist: modes_keras





1) Packages that import from leaf packages
- model: provides structure and weights of models
  - imports: data, util





Modeles that call others:
- hinton_predict: data, model,          *prediction*
- attack: data, model, prediction
-


Main programs:
- train models:
 - uses: data, model, layer(obscure)

