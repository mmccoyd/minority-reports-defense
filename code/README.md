[![License](https://img.shields.io/badge/License-BSD%202--Clause-orange.svg)](https://opensource.org/licenses/BSD-2-Clause)


# Minority Reports Defense

Minority Reports Defense
  defends an image classification model against a patch attack
  that changes an area of the image.
Its results are described in our paper
 ['Minority Reports Defense: Defending Against Adversarial
  Patches'](https://arxiv.org/pdf/2004.13799.pdf).


# TLDR shell

```sh
code % ./bin/docker_build
code % ./bin/docker_run 
mr-docker:/tf/code/src $ python -m main
```
Results appear in /tf/results
This runs code/src/ main.py controlled by config.cfg.


# TLDR Jupyter

```sh
code % ./bin/docker_build --jupyter
code % ./bin/docker_run --jupyter
```
Open:
 http://127.0.0.1:8888/?token=foo
 in firefox



# Instalation

The easiest instalation is to create a docker image with the needed
 tensorflow and other python packages and this directory of code.
Assuming a unix machine with docker installed,
 this will create a docker image 'mr-defense-jupyter'.
An Nvida GPU is desireable.
```shpi
code % ./bin/docker_build --jupyter

```

 

# Usage

The easiest demonstration is 
To replicate our analysis on the models we have tested.
```sh
code % ./bin/docker_run --jupyter
```
This will mount the source
  and use Home/.cache|.keras|tensorflow_dataset for tensorflow files.

Code is configured to train one model on CIFAR-10
  and report clean and certified accuracy.




# Quick Start

- Requires tensorflow 2.4 and other packages in requirements.txt
- Dataset used will be downloaded and stored by tensorflow
- Run from code/src/
- Results will be created in code/../results/


# Use

## In shell container

Create docker image with requirements and code, run image.
Run Minortiy Reports in container.
```
host code % ./bin/docker_build
host code % ./bin/docker_run

mr-docker:/tf/code/src $ python -m main
```
Results and logs appear under /tf/results


## In notebook container

Build and run image.

```
host code % ./bin/docker_build --jupyter
host code % ./bin/docker_run --jupyter
```

Then load indicated URL from terminal into browser.
Notebooks are in code/notebooks.

For tensorboard, run tensorboard on the host in an environment,
  not the container, using Chrome or Firefox.
```
(mr-22) code $ tensorboard --logdir ../../results/logs
```


## On host from src

```
code $ pip install tensorflow
code $ pip install -r requirements.txt
code $ cd src

src $ python3 -m main
```


# Results

Running will:

- Train the Springenberg et al. CIFAR-10 model once.
- Use 60 epochs, as the 200 epochs did not add much.
- Measure clean and certified accuracy on the validation sets.

Training the model should take about 8 hours on a server CPU.
Creating the prediciton grids takes about 20 minutes.

## src/config.cfg

Config for this should be:

```
core: cifar10.striving.StrivingAllCnnCSparse:7
reps: [0]
epochs: 60
pred_grid_cnt: 5000
lower_num_images: 5000
```

The config file lists some epochs that give decent quick results.

# Result files

Take about ~300MB.

Results are saved as:
../results/19_12_<dataset_name>/
  data_<date_time>/
    model_occlude<n>_<data_time>_ep<epochs>/
      metric_soft.txt   <- has FP and clean and cert acc for various parameters
      + saved models, prediction grids, logs, occluded error rates, etc

# Some details

Running main.py runs separate mains in sub packages for:
* dataset randomization
* model training and reporting
* benign validation image predictions
* certified accuracy measurement.

The first time a dataset is used 10 randomized splits are created.
A sysmlink then points to that directory as the current randomization,
 for that dataset.

Training models uses that symlink to find the number of randomizations it wants,
 creating a subdirectory with the models it trains and various logs.
A sysmlink then points to that directory as the current set of models,
 for that dataset.

Creating the prediction grids loads the current models and evaluates
  with all occlusions of the validation set.
The grids are stored in the same root directory for the models.
Occluded error rate statistics are computed and stored in pred_stats.txt

The metric to evaluate images is run using those prediction grids.
False positive and certified accuracy rates are stored in metric_soft.txt.

Each phase often saves some of the config.cfg that drove it
 and later stages often use that saved information.
But it is not always logical or consistent.
Best to ensure the config.cfg file agrees with what you are trying to do if
 you run individual phases of the overall computation. 

Conceptually most of the above happens in a model around the client_model.
That is partially the case in the code, but it is not all there yet.

The models defended all live in client_model/.
All they care about is that they take input of [image, mask] and produce good
  logit predictions for the dataset classes
  on partially occluded images they are fed with matching masks.

Prediction grids can be plotted with the plot and plot_grid packages.
But that is not as `push the button` clean, but reasonably close.

Any file 'main_foo.py' is meant to be run from the shell.
Others are not.
The foo.test packages are more smoke tests, and many are out of date.
Tensorflow still gives warning, sometimes errors;
  most main_foo's print 'Done foo.' when finished cleanly.
