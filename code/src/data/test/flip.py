## Copyright (C) 2018, Michael  McCoyd
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Flip images intensity to fix error, depends on read flipping and write not.
"""

import os

import data.util

DIR = ('../../results_gtsrb_10_12/'
       'attack_q_20181129_034538/'
       'attacks_size10_conf3.75_rep0_start000_20181129_072812'
       )
def main():
    entries = os.scandir(DIR)
    for entry in entries:
      if not entry.is_dir():
        root, ext = os.path.splitext(entry.name)
        #print(root, ext)
        if ext == '.png':
          path = os.path.join(DIR, root)
          img = data.util.read_png_color(path)
          print('.', end='', flush=True)
          data.util.save_png_color(img, path)


if __name__ == '__main__':
  main()
