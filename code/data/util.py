## util.py -- small image utilities
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Image utilities"""

import numpy as np

def make_float(images: np.ndarray) -> np.ndarray:
  """Change from [0,255] to [-0.5, 0.5], add channel axis."""
  images = np.expand_dims(images, 3)
  images = images.astype(np.float32)
  images = np.multiply(images, 1.0 / 255.0, images)
  return np.subtract(images, 0.5, images)

def img_to_str(img1: np.ndarray,
               img2: np.ndarray=None,
               scale: float = 0.5,
               intensity_map: np.ndarray=np.array(list(" .,:;ox%#@"))
              ) -> str:
  """Convert image of h x w x 1 into string of lines of gray scale chars.

  Pixels assumed in [-0.5, 0.5].
  If img2: put in row with delta: "img1 scaled_delta img2".
  You can see infinitesimal changes down, with an even map length.
  To see them up, you need to increase the scale, by orders of magnitude.

  If ten in map, want first centered on 0.5, last on 9.5 (and 10.0000).
  Floor and clipping off the 10.0 does that.
  """
  # Concatenate images with diff
  if img2 is not None:
    scaled_delta = (img2 - img1) * scale
    img1 = np.concatenate((img1, scaled_delta, img2), axis=1)
  img = np.squeeze(img1)

  # Turn into string of lines of chars
  len_map = len(intensity_map)
  index = (img + 0.5) * len_map # plus the 10 off end.
  index = np.floor(np.clip(index, 0, len_map - 0.1)).astype(int)
  chars = intensity_map[index]
  lines = [''.join(l) for l in chars]
  return '\n'.join(lines)

def print_imgs_in_rows(imgs: np.ndarray,
                       intensity_map: np.ndarray=np.array(list(" .,:;ox%#@"))
                      ) -> None:
  """Print images as rows of 4."""
  row_count = 5
  num_imgs = imgs.shape[0]
  for cur in range(0, num_imgs-row_count+1, row_count):
    row_imgs = (imgs[cur], imgs[cur+1], imgs[cur+2], imgs[cur+3], imgs[cur+4])
    img = np.concatenate(row_imgs,
                         axis=1)
    img = np.squeeze(img)

    # Turn into string of lines of chars
    len_map = len(intensity_map)
    index = (img + 0.5) * len_map # plus the 10 off end.
    index = np.floor(np.clip(index, 0, len_map - 0.1)).astype(int)
    chars = intensity_map[index]
    lines = [''.join(l) for l in chars]
    print('\n'.join(lines))
