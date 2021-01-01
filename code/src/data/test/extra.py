stuff to add to builer as sub class to help debug


  def _debug_raw_as_dataset(self):
    """Raw data from source for debuging preprocessing."""
    return {'train': self._data_dict['train'],
            'validation': self._data_dict['validation']}

  def _debug_float_as_dataset(self):
    """Raw data from source for debuging preprocessing."""
    return {'train': self._data_dict['train'].map(op_float),
            'validation': self._data_dict['validation'].map(op_float)}

  #def _square_as_dataset(self):
  #  """Raw data from source for debuging preprocessing."""
  #  return {
  #    'train': self._data_dict['train'].map(op_float).map(map_it),
  #    'validation': self._data_dict['validation'].map(op_float).map(map_it)
  #  }
