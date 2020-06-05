# Minority Reports Defense

Source code for the paper
 'Minority Reports Defense: Defending Against Adversarial Patches'.

# Quick Start

- Requires tensorflow 2.2 and other packages in requirements.txt
- Dataset used will be downloaded and stored by tensorflow
- Run from code/src/
- Results will be created in code/../results/


# Setup

We describe creating and using a docker image.


Create docker image with requirements and code.
```
code %  docker build --tag mr-tf .
```

Run image and view notebooks in browser
```
code $ ./bin/docker_run.sh
# Then load indicated URL from terminal into browser
# Use Chrome or Firefox if you want Tensorboard.
```
Run tensorboard on the host in an environment,
  not the container.
```
(mr-22) code $ tensorboard --logdir ../../results/logs
```









## Running in terminal
You can also run from src/ if you have the right python packages.
```
code $ pip install -r requirements.txt
code $ cd src
src $ python3 -m main
```


Will:
- Train the Spingerberg et al. CIFAR-10 model once.
- Use 60 epochs, as the 200 epochs did not add much.
- Measure clean and certified accuracy on the validation sets.

Training the model should take about 8 hours on a server CPU.
Creating the prediciton grids takes about 20 minutes.

## src/config.cfg
Config for this should be:
```
client_model_and_occlude: cifar10.striving.StrivingAllCnnCSparse:7
reps: [0]
epochs: 60
pred_grid_cnt: 5000
lower_num_images: 5000
```
The config file lists some epochs that give decent quick results.

# Results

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
