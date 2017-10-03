# Committing

First run pylint:

```
$ python3 -m pylint *.py data kerasmods
```

## for scipy.misc.imsave utility png saves
Linux: apt-get install python3-pil 
OS X: $ xcode-select --install
      # pip3 install pillow

# Code standards

Follow the python, google python, and tersorflow standards:
- https://www.python.org/dev/peps/pep-0008/
- https://google.github.io/styleguide/pyguide.html
- https://www.tensorflow.org/community/style_guide

Extra comments:
- keep all the imports together in order of: 
    python libs, extra libs (keras, numpy, tensorflow), our modules.
- Write good one line method descriptions that are the best one line summary.
- limit lines to 80 chars max.
- no magic constant litterals in code, define them up front:
    e.g. 12, ‘result_file’, etc.
    the idea is to write them in one place only, and to make it obvious where.

Run pylint. Other checker options are pyflakes, flake8, Pychecker.

# Type Checking

To help keep things straight, I've added type annotations
see:
http://mypy.readthedocs.io/en/latest/cheat_sheet_py3.html

Install:    `# pip3 install mypy`
Use: `$ mypy foo.py`
  also editors: atom and PyCharm.

# Datasets

Do not check these into git.
