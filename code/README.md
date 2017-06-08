# Project for working on Area Defense for adversarial examples on MNIST.

## How to run

Run from code/ as

$ python3 -m main -epochs 10 -repeats 3 -trim 6000 -log True

## Committing

First run pylint:

```
code$ python3 -m pylint *.py data kerasmods
```


## File structure

Designed to mirror codeocean.org

```
/ [root]
├── code
│   ├── LICENSE
│   ├── README.md
│   ├── main.py
│   ├── ...
│   └-  data
|        |- mnist.py
|        |- util.py
├── data
│   └── datasets
|         └── mnist.npz
└── results
    └── [your future results]
```

## Datasets

Do not check these into git.

They will be downloaded to data/datasets automatically.

## License

This code is provided under the BSD 2-Clause, Copyright 2017 to Michael McCoyd.