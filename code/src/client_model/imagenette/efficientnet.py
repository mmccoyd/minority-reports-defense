## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""EfficientNet for Imagenette."""

from tensorflow.keras import layers, models, optimizers
from tensorflow.keras import applications

from client_model.imagenette import INPUT_SHAPE, NUM_LABELS, efficientnet_tf
from lib.util.tensor import debug_call

USE_OUR_EFF_NET = False
DROPOUT_RATE=0.2

DEBUG = True

class EfficientNet(models.Model):
  """[image, sparsity] -> logit. Adds new top to pretrained model."""

  data_gen_args = dict(rotation_range=1,
                       zoom_range=0.1,
                       width_shift_range=0.1,
                       height_shift_range=0.1) # Good for Fashion and MNIST
  data_gen_args = {}

  def suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adam."""
    opt = optimizers.Adam()
    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt

  def __init__(self):
    """Add top to pretrained model. Pass input/output to parent."""
    print(f'{type(self).__module__}.{type(self).__name__}')

    # Use TF's or our EfficientNet class
    if USE_OUR_EFF_NET:
      eff_class = efficientnet_tf.EfficientNetB0
    else:
      eff_class = applications.EfficientNetB0

    # EfficientNet Conv layers
    tf_model = eff_class(
        include_top=False,
        weights=None,
        input_shape=INPUT_SHAPE)
    if DEBUG:
      tf_model.summary()

    # Conv image inputs from model
    f_in = tf_model.get_layer('input_1').input

    # Sparse input: from our model or a dummy one
    if USE_OUR_EFF_NET:
      s_in = tf_model.get_layer('input_sparse').input
    else:
      s_in = layers.Input(shape=INPUT_SHAPE[:2] + (1,), name='input_sparse')

    # Conv output of EfficientNet
    f_ten = tf_model.get_layer('top_activation').output

    # Fully connected top
    f_ten = layers.GlobalAveragePooling2D(name='avg_pool')(f_ten)

    f_ten = layers.Dropout(DROPOUT_RATE)(f_ten)
    f_ten = layers.Dense(NUM_LABELS)(f_ten)
    logits = f_ten

    super().__init__(inputs=[f_in, s_in], outputs=logits)

    self.mr_pretrained_model = tf_model

  ##@debug_call(DEBUG)
  def call(self, inputs, *args, **kwargs):
    """Debug wrap of call so we can log its I/O shapes."""
    return super().call(inputs, *args, **kwargs)

  def mr_set_pretrained_as_trainable(self, trainable: bool = True):
    """Set if any pretrained weights should be trainable."""
    self.mr_pretrained_model.trainable = trainable
