# Detailed Overview

See [../README.md](../README.md) for highlevel overview.

## Terminology

We defense against stickers up to some size,
 with an occlude area strided accross the image. So:
- sticker_size: the max sticker we can certify against
- occlude_size: size of occlude area
- stride: how we move that occlude area across the image

The right combination of occlude and stide provides a guarantee about
 some size sticker.
 
But this relationship is not embedded in this code, nor really is sticker size.
The relationship is only in the stride and occludes we set in config.
Such as:
- MNIST normal resolution:
   stride 1 occlude 7 -> certifies against a 5x5 sticker
- MNIST: doubled resolution:
   stride 2 occlude 16 -> certifies against a 10x10 sticker.


## Sequence of program use 


### Choose data randomizations of train/validation for experiment repeats
  - data.main_data_prep
     * in: <none>
	   * out: dataset

## Train model

  ## Train model
  - model.main_train
     * in: dataset<r>
	   * out: model_all_pixel,

    ## Report accuracy
    - model.main_train_report
       * in: dataframes of repetition validation accuracy
	     * out: plot of accuracy mean and std dev

  ## Predictions on benign
  - main_gridpredict
     * in: model_occlude, model_all_pixel, dataset
     * out: preds<n>.npz with occluded and grid predictions on validation

  ## Pick benign targets
	- prediction.main_pick_targets

# Attack

  ## Probe
	- attack.main_prode

  ## Report probes

  ## Pick example attack images
  - attack.main_pick_rand_attacks


## Find properly labeled images to attack
  - attack.


## Pick attack targets








# Evaluate benign and attack images

## Plot evaluation grids to visualize



# Terms
The terms 'full net' and all-pixel mean the same, all-pixel is the newer.
They are the network or predictions based on all the pixels of the image,
  non are obscured, so they use the full network.
