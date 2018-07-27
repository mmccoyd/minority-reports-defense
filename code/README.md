# Minority Reports Defense

Using an ensemble of CNNs that each see a different obscured view of an image
to detect an adversaial sticker attack.


# Running

- Run from ./src, with tensorflow and keras.
- Datasets will be downloaded to ../data
- Results will be created in ../results

```
$ cd src
$ source ~/venv/tf19-env/bin/activate  # if you've created an isolated venv
(tf19-env)$ python3 -m test.main_versions
(tf19-env)$ python3 -m main -epochs 10 -repeats 3 -trim 6000 -log True
```

# Use

Run the following commands in sequence as needed.
See individual command --help for more information. 


## Train

```
$ python3 -m main_trainmodels  -trim 20000  -repeats 3  -epochs 10 -doall
```

Which saves to ../results/models/models input paremeters and trained models.
If you do all the obscure areas, each repeat saves about 2GB of models.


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
