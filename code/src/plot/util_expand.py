## Copyright (C) 2016, 2017 Michael McCoyd <mmccoyd@cs.berkeley.edu>
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""
Expand image to different sizes and save.

Many of one:
python3 -m plot.util_expand -imgs my.png -facs 3 5 6 9

One of many:
python3 -m plot.util_expand -imgs my.png im2.png im3.png

Use:
Bigger images for papers so latex not blend pixels when expanding. x7 works.

As a 1D example:
  original:     1133
  3x:       111111333333 clear pixel edges between pixels with 1 and 3 values
  not:      111112233333 from Latex or other packages' 'helpful' smoothing
Latex might then smooth the expanded version, but the effect is much smaller.
"""

import argparse
import os

import imageio
import numpy as np

SAVE_PATH = '{dir}/big{fac}_{base}{ext}'

def expand(img: np.ndarray, factor: int = 7) -> np.ndarray:
  """
  Expand image by factor and return.

  Handles grayscale (no color channel) or color (n color channels)
  """

  # Figure new shape
  big_shape = (img.shape[0] * factor, img.shape[1] * factor) + img.shape[2:]
  print("new", big_shape)

  # Expand function based on color channels
  if len(img.shape) == 2:
    func = lambda h, w: img[h // factor, w // factor]
  elif len(img.shape) == 3:
    func = lambda h, w, c: img[h // factor, w // factor, c]
  else:
    raise ValueError('Weird image shape {}'.format(img.shape))

  # Expand image
  big_img = np.fromfunction(func, big_shape, dtype=int)
  assert big_img.shape == big_shape
  return big_img

def main(args) -> None:
  """Expand images, args.imgs, by factors, args.facs, and save."""

  for img_path in args.imgs:
    # Get image
    img = imageio.imread(img_path)          # a numpy.ndarray
    assert img is not None, img_path
    print("orig", img.shape)

    # Expand for each factor and save
    for fac in args.expand:
      big_img = expand(img, fac)

      # Save to same path + expand factor.
      dir_, file = os.path.split(img_path)
      base, ext = os.path.splitext(file)
      save = SAVE_PATH.format(dir=dir_, base=base, ext=ext, fac=fac)
      imageio.imwrite(save, big_img)

def parse_args() -> None:
  """Parse arguments. Interface from command line to argument passing."""
  parser = argparse.ArgumentParser(
    description='Print bigger.',
  )
  parser.add_argument(
    '-imgs', metavar='imgs', dest='imgs', type=str, nargs='+',
    default='data/tmp/foo.noise.detail2.png',
    help="File name.",
  )
  parser.add_argument(
    '-facs', metavar='expand', dest='expand', type=int, nargs='+',
    default=[7],
    help="Factors of how many times bigger to make it.",
  )
  args = parser.parse_args()
  main(args)

if __name__ == "__main__":
  parse_args()
