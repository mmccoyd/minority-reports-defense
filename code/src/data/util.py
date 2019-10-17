## Copyright (C) 2017, 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Small image utilities, to float, to string, diff, to/from png"""

from typing import Tuple

import numpy as np
import scipy.misc

def make_float(images: np.ndarray) -> np.ndarray:
  """Change from [0, 255] to [0.0, 1.0], add channel axis.

  shape: (n, 28, 28) -> (n, 28, 28, 1)
      or    (28, 28) -> (28, 28, 1)
      or      (foo,) -> (foo, 1)
  """
  if images.ndim == 3: # if images from MNIST, add channel (4th) dim.
    res = np.expand_dims(images, -1) # add at end regardless of shape
  else: # if images from GTSRB, already have channel (4th) dimension.
    res = images
  res = res.astype(np.float32)
  res = np.multiply(res, 1.0 / 255.0, out=res)
  return res

def img_to_255(img: np.ndarray) -> np.ndarray:
  """Convert [0.0, 1.0] image -> [0, 255] image."""
  print('imag to 255', img.shape)
  if img.shape[2] == 1:
    return 0   # why??
  if img.shape[2] == 3:
    img = np.multiply(img, 255)
    return np.round(img).astype(np.uint8)

def img_to_str(img1: np.ndarray,
               img2: np.ndarray = None,
               scale: float = 0.5,
               intensity_map: np.ndarray = np.array(list(" .,:;ox%#@")),
               per_channel = False,
               is_255 = False
              ) -> str:
  """Convert image of h x w x c into string of lines of gray scale chars.

  Pixels assumed in [0.0, 1.0].
  If img2: put in row with delta: "img1 scaled_delta img2".
  You can see infinitesimal changes down, with an even map length.
  To see them up, you need to increase the scale, by orders of magnitude.

  If ten in map, want first centered on 0.5, last on 9.5 (and 10.0000).
  Floor and clipping off the 10.0 does that.
  """
  # Call recursively if per_channel
  if is_255:
    img1 = img1 / 255.0
    if img2:
      img2 = img2 / 255.0
  if per_channel:
    return '\n'.join(
      [img_to_str(img1[:, :, c:c+1],
                  None if img2 is None else img2[:, :, c:c+1],
                  scale, intensity_map)
       for c in range(img1.shape[2])
      ])
  # Average channels otherwise
  else:
    img1 = np.mean(img1, axis=2, keepdims=True)
    if img2 is not None:
      img2 = np.mean(img2, axis=2, keepdims=True)

  # Concatenate images with diff
  if img2 is not None:
    img2 = np.mean(img2, axis=2, keepdims=True)
    scaled_delta = (img2 - img1) * scale
    img1 = np.concatenate((img1, scaled_delta, img2), axis=1)
  img = np.squeeze(img1)

  # Turn into string of lines of chars
  len_map = len(intensity_map)
  index = img * len_map # plus the 10 off end.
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
    index = img * len_map # plus the 10 off end.
    index = np.floor(np.clip(index, 0, len_map - 0.1)).astype(int)
    chars = intensity_map[index]
    lines = [''.join(l) for l in chars]
    print('\n'.join(lines))

def save_png(img: np.ndarray, name: str) -> None:
  """Save one [0.0, 1.0] image in PNG file format.

  Input is [-0.5, 0.5] [Dark, Light].
  .png gets appended to name.

  Ignoring that  MNIST/FASHION are really invented and [Light, Dark]
  """
  # Grayscale squeeze
  if img.shape[2] == 1:
    img = np.squeeze(img) # remove channel

  # [Dark, Light] [0.0, 1.0] -> [0, 255]
  img = np.multiply(img, 255)
  img = np.round(img).astype(np.uint8)

  # Save to file
  assert img.dtype == np.uint8 # MUST be uint8 else imsave scales intensity
  scipy.misc.imsave(name + '.png', img)

def read_png_color(name: str) -> np.ndarray:
  """Load one image from PNG file format.

  PNG color uses  [0, 255]    as [dark, light], shape (48, 48, 3).
  Output is float [0.0, 1.0] as [no, all],     shape (48, 48, 3).
  .png gets appended to name.
  """
  # Read image, assert channels
  img = scipy.misc.imread(name + '.png')
  assert img.shape[2] == 3, img.shape

  # Make floats
  img = img.astype(np.float32)
  img = np.multiply(img, 1.0 / 255.0, out=img)
  return img

def read_png_gray(name: str) -> np.ndarray:
  """Load one image from PNG file format.

  PNG grayscale uses [0, 255] as [dark, light], shape (28, 28).
  Output is float [0.0, 1.0] as [dark, light], shape (28, 28, 1).
  .png gets appended to name.
  """
  # Read file
  img = scipy.misc.imread(name + '.png')
  assert img.shape == (28, 28), img.shape

  return make_float(img)

def box_graph_gtsrb_split(data_train, data_valid):
  """Graphicaly show tracks of train and validite by class."""
  print('data.util.box_graph_gtsrb_split:')

  # Find classes in each,
  train_cls = np.unique(data_train.trueLab)
  valid_cls = np.unique(data_valid.trueLab)
  print('Train classes include: \n{}\nValid classes include: \n{}'.format(
    train_cls, valid_cls))
  assert train_cls.size == valid_cls.size, (train_cls.size, valid_cls.size)

  for cls in train_cls:
    print('{:2d}: '.format(cls), end='')

    # Find train tracks
    train_recs_with_cls = data_train[data_train.trueLab == cls]
    train_tracks = np.unique(train_recs_with_cls.track)

    # Find valid tracks
    valid_recs_with_cls = data_valid[data_valid.trueLab == cls]
    valid_tracks = np.unique(valid_recs_with_cls.track)

    # Check not intersect
    intersection = np.intersect1d(train_tracks, valid_tracks)
    assert not intersection.size

    # Print if each track in train|valid|both|neither
    max_track = max(train_tracks[-1], valid_tracks[-1])
    for track in range(max_track + 1):
      in_train = track in train_tracks
      in_valid = track in valid_tracks

      if in_train and in_valid:
        print('▓', end='')
      elif in_train:
        print('▁', end='')
      elif in_valid:
        print('▉', end='')
      else:
        print(' ', end='')

    # Print train/valid stats within the class
    print('<        ratio: {:4.2f}, T: {:2d} V: {:2d} {}'.format(
      train_tracks.size / (max_track + 1), train_tracks.size,
      valid_tracks.size, str(valid_tracks)))

def mask_array(feature_shape: Tuple[int, int, int], occlude_size: int,
               dtype=np.uint8
               ) -> np.ndarray:
  """Mask for each occlude location: occlude: 0, rest: 1. -> 5D array.

  Args: dtype: works with ints, floats, bool
  Returns: array with shape (rows-size+1, cols-size+1, rows, cols, chanels)
  """
  f_rows, f_cols = feature_shape[:2]
  m_rows, m_cols = f_rows - occlude_size + 1, f_cols - occlude_size + 1
  masks = np.ones((m_rows, m_cols) + feature_shape, dtype=dtype)
  for row in range(m_rows):
    for col in range(m_cols):
      masks[row, col, row:row+occlude_size, col:col+occlude_size, :] = 0
  return masks
