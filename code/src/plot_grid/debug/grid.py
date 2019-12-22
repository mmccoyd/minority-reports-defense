## Copyright (C) 2017-2019 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Debug utils for grid"""

from functools import wraps

# Decorators
def _debug_get_lab_freq(debug):
  """Decorator logs I/O. `@debug_build(DEBUG)`"""
  def decorator(func):
    @wraps(func)
    def wrapped_func(*args, **kwargs):
      if debug:
        print('\nGrid argmax:\n' +
              np.array2string(args[0], max_line_width=300, threshold=5000))
      ret = func(*args, **kwargs)
      if debug:
        assert math.isclose(1, ret.freq.sum(), rel_tol=0.0001), ret[:, 1].sum()
        print('labs and freqs:\n', np.array2string(ret, max_line_width=300))
      return ret
    return wrapped_func
  return decorator


# DEBUG Helpers
def _debug_print_lab2grid_color_mapping(lab2grid_color) -> None:
  """Print used labs with freqs, row of 1..n, and lab2grid_color."""
  print('Label to grid freqency mapping:\n'
        '  labs:       {}\n'
        '  grid_place: {}'.format(
    np.array2string(np.arange(lab2grid_color.size), separator='   ',
                    max_line_width=250),
    np.array2string(lab2grid_color, separator='    ', max_line_width=250)),
    flush=True)
