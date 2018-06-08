# Result Contents

## model_<dataset>_<date>_<params>_<repeats>

Models, all pixel and grid, and prediction on them

give: ids of train/validate,
      model weights,
      predictions on validation images

code: main_trainmodels: data.get_store, model.getmodelstore, 
      main_gridpredict: data.restore_store, model.getmodelstore, prediction.

## attack_q_<date>_<reps>

Success for different size attacks

use: first 100 / 200 of validation images as bases
      to produce possibly multiple attacks per base
	 
give: attack size, confidence, success rates,
      attack images

code: attack.main_quantify: data, model, prediction, attack

# attack_bulk TODO


## plot

Plots comparing metrics of validaiton and attack images

use: attack_bulk

give: 

code: metric

