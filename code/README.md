# Minority Reports Defense

Source code for the paper
 'Minority Reports Defense: Defending Against Adversarial Patches'.

# Quick Start

- Requires tensorflow 2.1 and other packages in requirements.txt
- Dataset used will be downloaded and stored by tensorflow
- Run from code/src/
- Results will be created in code/../results/

Running:
```
code $ pip install -r requirements.txt
code $ cd src
src $ python3 -m main.py
```
Will train a simple CIFAR-10 model four times on different data randomizations
 and measure certified accuracy on the validation sets.

Training each model takes about an hour on a server CPU (x4).
Creating the prediciton grids takes about 20 minutes each (x4).
The epochs can be drasticaly cut for just quick results, as can the repetitions.

# Results

Take about a Gig.
About 200 MB for each model, plus grid prediction files.

Results are saved as:
../results/19_12_<dataset_name>/
  data_<date_time>/
    model_occlude<n>_<data_time>_ep<epochs>/
      metric_soft.txt   <- has FP and Cert acc for various parameters
      + saved models, prediction grids, logs, occluded error rates, etc

# Configuration

src/config.cfg controls:
- client_model_and_occlude: from models in client_model
- reps: the number of repetitions of the experiment
- epochs: how long to train the inner model

The config file lists some epochs that give decent quick results.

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
