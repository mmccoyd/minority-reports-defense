# Data/Model use

# Sequence of Creation

- main_data_prep
   * in: <none>
	 * out: dataset
- main_train_models{_gtsrb}
   * in: dataset<r>
	 * out: model_all_pixel, 
- main_gridpredict
   * in: model_occlude, model_all_pixel, dataset