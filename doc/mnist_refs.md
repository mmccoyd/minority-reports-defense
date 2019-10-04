# MNIST info


# Results lists:
- http://rodrigob.github.io/are_we_there_yet/build/classification_datasets_results.html


# Some top results
Error Title                                                Date/Where 
0.21%	Regularization of Neural Networks using DropConnect	ICML 2013
0.23% Multi-column Deep Neural Networks for Image Classification, 2012
0.23% APAC: Augmented PAttern Classification with Neural Networks, 2015
0.24% Kaggle published kernel, Chris Deotte, 2018


# Kaggle
- https://www.kaggle.com/c/digit-recognizer/discussion

# Chris Deotte

- How to Choose CNN Architecture MNIST
  * Picking in turn: # conv-subsample pairs, feature maps, dense layer, dropout
	* Advanced: double convolutions, conv as dropout, batch normalize, data aug.
  * https://www.kaggle.com/cdeotte/how-to-choose-cnn-architecture-mnist

- 25 Million Images! [0.99757] MNIST
  * Discuss running above, augments from LeNet5
	* Parameter grid search results
  * List other high accuracies: DropConnect .21, MCDNN .23, APAC .23, 
  * https://www.kaggle.com/cdeotte/25-million-images-0-99757-mnist

- MNIST-CNN-99.75  (run of above)
  * ensemble of 15: 0.255% error, 99.745% acc, std dev 0.020.
  * single: 0.359% error,  99.641%, std dev 0.047
	* 35 epochs
  * https://github.com/cdeotte/MNIST-CNN-99.75
