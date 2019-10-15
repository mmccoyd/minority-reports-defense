# Attack Package

Create and manage attack meta data, images, and predictions.

Predictions go in the same directory but use the prediction package API.

# Input
- External data radomizations, models, predictions set is in logs

# Terminology
- Base image: Benign image used as start point for attack, correctly labeled.
- Target: one of the least predicted labels for a base image.
- Probe: Trying a base image for attack, that might not succeed even undefended.
- Attack: Created image that fools the classifier, possibly just if undefended.
- Picked attack: One random attack per successful probe, to evalute defense

# Data
- Targets for attacks: files targets_predict_range<r>,
    - made by: main_pick_targets, store_target
		- read by: store_target
- Probes of all positions: probe meta sub dirs attacks_size<>_conf<>_rep<r>
    - made by: main_quantify, store_probe
		- read by: store_probe
- Attacks: in probe sub dirs
    - made by: main_quantify, store_attack
		- read by: store_attack
- Picked: attack name and dir in picked_attacks<r>

- Predictions on picked:  files preds<r>
- Metrics on predictions: files metrics<r>


# Sequence of Creation
- main_pick_targets
   * in: prediction softmax
   * out: targets
- main_probe
   * in: targets, model
   * out: probes, attacks
  - main_quantify_report -> stats on probe succes
- pick_rand_attack -> 1 attack from each success

- 

# Internal Details

We store probe and attack data in several subdirectories for one repetiton
  as they might be created in separate runs, as they take many hours.
We've called each such run a batch.

Code to access probe and attack metadata and attack images
  walks this subdirectory tree.

We return meta data in pandas DataFrames, usually indexed by base image id.


# How storaged

- results_foo/
  - attack_q_date/
     - targets<r>
		 - targets_log.txt

	   - probes_sizeS_confC_rep<r>_start<s>_date
			 - orig/
         - idI_trueT.png

	     - probe_log.txt
			 - probe_meta.txt

			 - attack_meta
			 - attack/
			   - id_true_target_size_row_col_conf.png



Usage:
1) Pick targets to use with main_targets  (main_pick_targets)
2) Measure success at targets for different sizes and confidences.
3) Use created attacks to train and measure defense.


# Target store

Greate random selection of targets with:

$ python3 -m attack.main_targets

Access targets via API:

target_store = attack.get_target_store('path')


# Quantify attack success



# Attack store

Attack images are stored in one directory per experiment repetition.

Log meta info about attacks and the base image.
  Log takes the place of the data store for original image datasets.
	Its data can be retrieved (TODO) and used in analysis.

# Attack architecture

We use the Carlini attack, limiting its allowed pixels to the sticker area.
For efficiency, we want the GPU to work on multiple images at once.
It is more efficient to fix the sticker and vary the image.


# Target Selection

Takes trained model and picks targets for images.

For images in the validation set,
gets soft max and picks one of the least likely classifications as the target.
Stores that classification in an array on disk for further use.

Input:
  dataset:
	  Name of data set to use
	  e.g.: models/models/config		
  model:
	  A model trained on the full images
	  e.g.: models/models/models0/model_all_pixels
	validation set:
	  Which images were reserved for validation set
	  e.g.: models/models/models0/data_permute		

# Prediction store

Predictions, on the attacks, are stored in the same directory,
  but are accessed using the prediction package API,
  by pointing it at the attack store base and specifying the repetition.
