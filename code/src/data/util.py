## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Small image utilities, to float, to string, diff, to/from png"""

import numpy as np
import scipy.misc

def make_float(images: np.ndarray) -> np.ndarray:
  """Change from [0, 255] to [-0.5, 0.5], add channel axis.

  shape: (n, 28, 28) -> (n, 28, 28, 1)
      or (28, 28) -> (28, 28, 1)
      or (foo,) -> (foo, 1)
  """
  if len(images.shape) == 3: # if images from MNIST, add channel (4th) dim.
    res = np.expand_dims(images, -1) # add at end regardless of shape
  else: # if images from GTSRB, already have channel (4th) dimension.
    res = images
  res = res.astype(np.float32)
  res = np.multiply(res, 1.0 / 255.0, out=res)
  return np.subtract(res, 0.5, out=res) # maybe return local

def img_to_str(img1: np.ndarray,
               img2: np.ndarray = None,
               scale: float = 0.5,
               intensity_map: np.ndarray = np.array(list(" .,:;ox%#@"))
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
  np.clip(index, 0, 9, index)  # BUG TODO
  chars = intensity_map[index]
  lines = [''.join(l) for l in chars]
  return '\n'.join(lines)

def print_imgs_in_rows(imgs: np.ndarray,
                       intensity_map: np.ndarray = np.array(list(" .,:;ox%#@"))
                      ) -> None:
  """Print images as complete rows of 4."""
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


def save_png(img: np.ndarray, name: str) -> None:
  """Save one image in PNG file format.

  Input is float grayscale [-0.5, 0.5] [light, dark], shape (28, 28, 1).
  Converted to grayscale [0, 255] as [dark, light] then saved.
  .png gets appended to name.
  """
  # Swap intensity meaning and convert to [0, 255]
  assert img.shape == (28, 28, 1), img.shape
  img = np.squeeze(img)
  img = np.multiply(np.subtract(1, np.add(img, 0.5)), 255)
  img = np.round(img).astype(np.uint8)

  # Save to file
  assert img.dtype == np.uint8 # MUST be uint8 else imsave will scale intensity
  scipy.misc.imsave(name + '.png', img)

def read_png(name: str) -> np.ndarray:
  """Load one image from PNG file format.

  PNG grayscale uses [0, 255] as [dark, light], shape (28, 28).
  Output is float [-0.5, 0.5] as [light, dark], shape (28, 28, 1).
  .png gets appended to name.
  """
  # Read file
  img = scipy.misc.imread(name + '.png')
  assert img.shape == (28, 28), img.shape
  img = 255 - img # swap intensity meaning

  return make_float(img)
