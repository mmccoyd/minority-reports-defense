# Contributing

Some standards to make all the code more readable.

Pylint
===

Run pylint before pushing and cleanup what it nags about!
Config file in code/src/.pylintrc enforces simple parts of below style.

Install:  `(tf-env) $ pip install pylint`

Run: `(tf-env) src $ python3 -m pylint foo.py bar.py *.py somedir`

If you really know better than it, you can add `# pylint: disable=foo` as needed.
Other checker options are pyflakes, flake8, Pychecker.

Code standards
===
Follow the 1) python, 2) google python, and 3) tersorflow standards:
- https://www.python.org/dev/peps/pep-0008/
- https://google.github.io/styleguide/pyguide.html
- https://www.tensorflow.org/community/style_guide

Extra comments:
- Keep all the imports together in order of: 
    python libs, extra libs (keras, numpy, tensorflow), our modules.
- Write good one line method descriptions that are the best one line summary.
- Max 80 chars per line.
- No magic constant litterals in code, define them up front:
    e.g. 12, ‘result_file’, etc.
    the idea is to write them in one place only, and to make it obvious where.

Type Checking
===
To help keep things straight, I've added type annotations
see:
http://mypy.readthedocs.io/en/latest/cheat_sheet_py3.html

Install:    `# pip3 install mypy`
Use: `$ mypy foo.py`
  also editors: atom and PyCharm.

Git
===
Do not check datasets nor results into git.

Misc
===
## for scipy.misc.imsave utility png saves
Linux: apt-get install python3-pil 
OS X: $ xcode-select --install
      # pip3 install pillow

Tensorboard
===
https://www.tensorflow.org/guide/graph_viz
```
(tf-env) results $ tensorboard --logdir store_base/logs/
browser to localhost:6006
```
