# Setup

- Debugger info must be in root dir given to tensorboard, NOT a subdir
- It is loaded there with timestamps embeded in file names
- Tensorboard locks on first set it loads. Need to restart board to see new set





LOG_DIR = '/tmp/logs/fit/'
LOG_DIR_SERIES = os.path.join(LOG_DIR,
                              datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
tf.debugging.experimental.enable_dump_debug_info(
  dump_root=LOG_DIR,
  tensor_debug_mode="FULL_HEALTH",	
  circular_buffer_size=-1)
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=LOG_DIR_SERIES,
                                                      histogram_freq=1)


$ tensorboard --logdir /tmp/logs/fit