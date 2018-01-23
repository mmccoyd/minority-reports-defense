# just a place holder, no licence

"""
place holder for gtsrb model
"""

from keras.models import Model

class GtsrbCNN(Model):
  """Placeholder class."""

  @classmethod
  def fromconfigfile(cls, cfg_file_obj):
    """Build the CNN from config file."""
    _ = cfg_file_obj

  def __init__(self, save: bool = False):
    """Build CNN from parameter arguments."""
    _ = save
    super().__init__()
