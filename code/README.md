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

## for scipy.misc.imsave utility png saves
Linux: apt-get install python3-pil 
OS X: $ xcode-select --install
      # pip3 install pillow

## Code standards

Follow the python, google python, and tersorflow standards:
 https://www.python.org/dev/peps/pep-0008/
 https://google.github.io/styleguide/pyguide.html
 https://www.tensorflow.org/community/style_guide

Extra comments:
- keep all the imports together in order of: 
    python libs, extra libs (keras, numpy, tensorflow), our modules.
- Write good one line method descriptions that are the best one line summary.
- limit lines to 80 chars max.
- no magic constant litterals in code, define them up front:
    e.g. 12, ‘result_file’, etc.
    the idea is to write them in one place only, and to make it obvious where.

Run pylint. Other checker options are pyflakes, flake8, Pychecker.

## Type Checking

To help keep things straight, I've added type annotations
see:
http://mypy.readthedocs.io/en/latest/cheat_sheet_py3.html

Install:    # pip3 install mypy
Use: $ mypy foo.py
  also editors: atom and PyCharm.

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

This code is provided under the BSD 2-Clause, Copyright 2017 to Michael McCoyd,
Won Park, Jason Liu
