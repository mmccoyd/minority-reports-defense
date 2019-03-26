# Data/Model use

# Sequence of Creation

- main_data_prep
   * in: <none>
	 * out: dataset
- main_train_models{_gtsrb}
   * in: dataset<r>
	 * out: model_all_pixel, 
- model.main_train_report
   * in: dataframes of repetition validation accuracy
	 * out: plot of accuracy mean and std dev
- main_gridpredict
   * in: model_occlude, model_all_pixel, dataset

