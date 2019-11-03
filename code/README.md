# Minority Reports Defense

# Running

- Run from ./src, with tensorflow (1.15)
- Datasets will be downloaded to ../data
- Results will be created in ../resultsxxx


```
$ cd src
$ source ~/venv/tf-env/bin/activate  # if you've created an isolated venv

<edit config.cfg as needed>

(tf-env)$ python3 -m main.py
```


Using an ensemble of CNNs that each see a different obscured view of an image
to detect an adversaial sticker attack.



# Use

Running main.py runs separate mains in sub packages for:
* data prep
* model training and reporting,
 - Which saves to ../results/models/models input paremeters and trained models.
* benign validation image predictions,
* target label selection
* attack


# Results

Get saved based under, for example:
../../results_19_09_22/
  data_mnist_date_time/
	  ...


WARN
WARNING MUCH OF BELOW IS OLD
WARN

## Attack

```
$ python3 -m main_attack  models/foo -trim
```

-> attack images


## Grid Predict

```
$ python3 -m main_gridpredict -modelbase ../results/models/models \
            -attack_images_dir foo/bar -doall
```

Reads: file data from main_trainmodels

- Reads model architecture, data parameters, and model weights from model_dir
  - for each repeat:
	  - prints summary of them
		- for either validation data or attack date if -attack_dir:
  		- records image ids
			- makes predictions for data images
		  - records softmax predictions

Produces:
  - ./results/predicts/
				- log_predict_<datetime>.txt
				- pred_softmax_<datetime>.npz

# File structure

Designed to mirror codeocean.org

```
/ [root]
├── code
│   ├── LICENSE
│   ├── README.md
│   ├── main_trainmodels.py
│   ├── main_gridpredict.py
│   ├── ...
│   └-  data
|        |- mnist.py
|        |- util.py
├── data
│   └── datasets
|         └── mnist.npz
└── results
    ├── models
    ├── predicts
    ├── attacks
    ├── attacks_predicts
		
```


## License

This code is provided under the BSD 2-Clause, Copyright 2017 to Michael McCoyd,
Won Park, Jason Liu
