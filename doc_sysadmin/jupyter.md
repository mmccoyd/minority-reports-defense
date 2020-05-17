# Project Jupyter

Has a) 'Jupyter Notebook' server and b) browser based IDE JupyterLab.

# Stacks

Jupyter has docker stacks that can be added to.

# Just Jupyter Notebook

A docker stack. Docker exposes notebook browser.

Quickstart:
  https://github.com/jupyter/docker-stacks # Quick start
Stacks List:
  https://jupyter-docker-stacks.readthedocs.io/en/latest/using/selecting.html
Common features:
  https://jupyter-docker-stacks.readthedocs.io/en/latest/using/common.html
  - user, group, dirs, 
Recipes for extras:
  https://jupyter-docker-stacks.readthedocs.io/en/latest/using/recipes.html
  - pip, upgraded python
  
Disk: notebooks on disk.
start-notebook.sh --NotebookApp.base_url=/some/path

Versions:
You should only use latest when a one-off container instance is acceptable
 (e.g., you want to briefly try a new library in a notebook).

Adding to: Jupyters stacks use conda but also provide pip.

# Example

Start notebook server in /home/jovyan, but with it mapped to host dir:
```
docker run \
 -p 127.0.0.1:8888:8888 \
 --name sci-note-test \
 --rm \
 -v /Users/$USER/jovyan:/home/jovyan \
 jupyter/scipy-notebook 
```

Use: Open is browser locally:
  http://127.0.0.1:8888/?token=<foo>


# More software

Like any docker stack, we can add more software.


# JupyterLab

Browser based IDE. Start server. Access from browser. Edit/Run code.

```
docker run --rm \
  -p 127.0.0.1:10000:8888 \
  -e JUPYTER_ENABLE_LAB=yes \
  --mount type=bind,src="$PWD",dst=/home/jovyan/work \
  jupyter/tensorflow-notebook  
```

Images:
- Jupyter's own images work for this. So adding to them would seem the plan.
- Tensorflow's jupyter images don't work. Maybe add jupyterlab + change CMD?


# Jupyter and Git
https://discourse.jupyter.org/t/how-to-version-control-jupyter-notebooks/566/2

- Jupytest
 https://jupytext.readthedocs.io/en/latest/using-server.html
 https://jupytext.readthedocs.io/en/latest/faq.html