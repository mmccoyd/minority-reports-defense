## util.py -- small image utilities
##
## Copyright (C) 2017, Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licenced under the BSD 2-Clause licence,
## contained in the LICENCE file in the root code directory.

"""Image utilities"""

import numpy as np
import scipy.misc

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


def save_png(img: np.ndarray, name: str) -> None:
  """Save one image in PNG file format.

  Input is float [-0.5, 0.5] [light, dark], shape (28, 28, 1).
  Converted to [0, 255] gray scale as [dark, light] then saved.
  .png gets appended to name.
  """
  # Convert to [0, 255]
  assert img.shape == (28, 28, 1), img.shape
  img = np.multiply(np.subtract(1, np.add(img, 0.5)), 255)
  img = np.round(img).astype(int)
  # write to file
  scipy.misc.imsave(name + '.png', np.squeeze(img))

def save_mnist(img: np.ndarray, name: str) -> None:
  """Save one image in MNIST file format.

  Input is float [-0.5, 0.5] [light, dark], shape (28, 28, 1).
  Saved as [0, 255] gray scale as [light, dark].
  .mnist gets appended to name.
  """
  # Convert to [0, 255]
  assert img.shape == (28, 28, 1), img.shape
  img = np.multiply(np.add(img, 0.5), 255)
  img = np.round(img).astype(np.uint8)

  # Write to file
  with open(name + '.mnist', 'wb') as out:
    # Write header
    out.write(b'\x00\x00\x08\x03' # magic number
              b'\x00\x00\x00\x01' # num images, MSB first (high endian)
              b'\x00\x00\x00\x1C' # num rows, MSB first
              b'\x00\x00\x00\x1C') # num columns, MSB first
    # Write pixels row-wise
    for i in range(img.shape[0]):
      row = img[i, :]
      out.write(bytes(row))

def read_mnist(name: str) -> np.ndarray:
  """Load one image from MNIST file format.

  Saved as [0, 255] gray scale as [light, dark].
  Output is float [-0.5, 0.5] [light, dark], shape (28, 28, 1).
  .mnist gets appended to name.
  """
  # Coded internally is if reading more than one image.
  # Read from file
  with open(name + '.mnist', 'rb') as infile:
    # Read header
    header = infile.read(16)
    assert header[3] == 3, header[3] # last byte of magic number
    assert header[7] == 1, header[7] # last byte of number of images

    # Read rows, convert to int
    imgs = np.zeros((1, 28, 28), dtype=np.uint8) # array of one image
    row = infile.read(28)
    i = 0
    while row:
      row_pixels = [row[j] for j in range(28)]
      imgs[0, i] = row_pixels
      row = infile.read(28)
      i += 1
  return make_float(imgs)[0]
