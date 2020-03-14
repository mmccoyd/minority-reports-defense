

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
