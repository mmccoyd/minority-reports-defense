## Copyright (C) 2020 Michael McCoyd <mmccoyd@cs.berkeley.edu>.
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""EfficientNet for Imagenette."""

from tensorflow.keras import applications, layers, models, optimizers

from client_model.imagenette import NUM_LABELS, efficientnet_tf
from lib.util.tensor import debug_call

USE_OUR_EFF_NET = False
DROPOUT_RATE=0.2

DEBUG = True

class EfficientNet(models.Model):
  """[image, sparsity] -> logit. Adds new top to pretrained model."""

  # TODO preprocessing args

  def mr_suggested_optimizer(_self, batches_per_epoch):
    """Suggested optimizer is Adam."""
    opt = optimizers.Adam()
    print(f'Client optimizer: {opt.get_config()}', flush=True)
    return opt

  def __init__(self, input_size: int):
    """Add top to pretrained model. Pass input/output to parent.

    Arg: input_size is length of square image side. Channels = 3 is assumed.
    """
    print(f'{type(self).__module__}.{type(self).__name__}: input:{input_size}')

    input_shape = (input_size, input_size, 3)

    # Which internal EfficentNet class: TF's or our's
    if USE_OUR_EFF_NET:
      eff_class = efficientnet_tf.EfficientNetB0
    else:
      eff_class = applications.EfficientNetB0

    # Conv layers from internal EfficientNet
    tf_model = eff_class(
        include_top=False,
        weights=None,
        input_shape=input_shape
    )

    # DEBUG HACK
    # Model w/o pretrained will train. But pretrained will not.
    # Let's steal weights
    #weights_model = eff_class(include_top=False, input_shape=MODEL_SHAPE)
    #tf_model.set_weights(weights_model.get_weights())

    if DEBUG:
      tf_model.summary()

    # Conv image inputs from model
    f_in = tf_model.get_layer('input_1').input

    # Sparse input: from our model or a dummy one
    if USE_OUR_EFF_NET:
      s_in = tf_model.get_layer('input_sparse').input
    else:
      s_in = layers.Input(shape=input_shape[:2] + (1,),
                          name='input_sparse')

    # Conv output of EfficientNet
    f_ten = tf_model.get_layer('top_activation').output

    # Fully connected top
    f_ten = layers.GlobalAveragePooling2D(name='avg_pool')(f_ten)

    f_ten = layers.Dropout(DROPOUT_RATE)(f_ten)
    f_ten = layers.Dense(NUM_LABELS)(f_ten)
    logits = f_ten

    super().__init__(inputs=[f_in, s_in], outputs=logits)

    # Save members. After parent constructor so create Functional Model.
    self.mr_pretrained_model = tf_model
    self.mr_input_shape = input_shape

  def mr_set_pretrained_as_trainable(self, trainable: bool = True):
    """Set if any pretrained weights should be trainable."""
    self.mr_pretrained_model.trainable = trainable

  def get_config(self):
    config = {'input_size': self.mr_input_shape[0]}
    base_config = super().get_config()
    return dict(list(base_config.items()) + list(config.items()))
