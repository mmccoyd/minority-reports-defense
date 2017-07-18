# Project for working on Area Defense for adversarial examples on MNIST.

## How to run

Start virtualenv where tensorflow is installed, if needed:
code $ source ~/tensorflow/bin/activate

Run from code/:
(tensorflow) code $ python3 -m main -epochs 10 -repeats 3 -trim 6000 -log True

## Committing

First run pylint:

```
code$ python3 -m pylint *.py data kerasmods
```

Follow good coding standards. 80 chars per line.
Good guidence is here: https://google.github.io/styleguide/pyguide.html
Some Tensorflow/Keras specific stuff is here: https://www.tensorflow.org/community/style_guide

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
