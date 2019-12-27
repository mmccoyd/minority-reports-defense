# Stuff about reporting attacks images, and metrics
# left out of current main_report_predicts





  ### Predictions
  # Prediction store, with all_pixel and grid predictions
  pred_store = prediction.PredStore(
    None if cfg.use_attacks else cfg.model_savedir_lnk)# for occl pred



  ### Data
  # Data store: .id, .trueLab, .image (orig)
  if not cfg.use_attacks:
    builder = data.get_builder(cfg, existing=True, train_ratio=TRAIN_RATIO,
                               sparse=False)
    data_records = builder.as_data(REP)['validation'][1]

  ### Attack
  # Attack store: .id, .trueLab, .target, .row/.col, .image
  else:
    attack_store = attack.get_store(STORE_BASE_ATTACK)
    gen_fact = attack_store.load_gen_attacks(REP)
    data_records = gen_fact.get_data(gen_fact.slice_whole)#->structured rec arra
    if DEBUG:
      print('data_rec', data_records.dtype)

  ### Metric filtering
  #metric_store = metrics.get_store(
  #  STORE_BASE_ATTACK if cfg.use_attacks else STORE_BASE)
  #met_vals, met_names = metric_store.read_metrics(REP)
  #met_vals = met_vals[:HACK_TRIM]
  #if DEBUG:
  #  print('met_vals\n', met_vals[:10])


  # Use metrics API to get a kernel of your choice (grid of values of kernel)
  #kernel = np.ones((grid_softmax.shape[0], 19, 19), np.float16)  # HACK all 1s



  # Find max kernel value for each prediction grid
  #our_metric = met_vals[:, 3]
  #    #np.arange(grid_softmax.shape[0]) #np.amax(kernel, axis=(1, 2))
  #if DEBUG:
  #  print('out_metric\n', our_metric[:20])
  #assert our_metric.shape == (num_preds,), (kernel.shape[0], (num_preds,))

  # Select just those with high metric
  #odds = our_metric == 10  # HACK .2
  #print('odd predictions:\n'
  #      '  shape {}\n'.format(grid_softmax[odds].shape,))
  #print('odds\n', odds[:20],
  #      '\nnum odds:', np.count_nonzero(odds))


      # Metric
    kern_det = ''
    #arg_max_kern = np.unravel_index(np.argmax(kern), kern.shape)
    ##print(arg_max_kern)
    #kern_det = cross_ent2str(grid_soft, arg_max_kern, cfg.vote_size,
    #                         full_img_soft)
    ##print(kern_det)

    # Metric grid
    kern_str = ''
    #print('Kernel')
    #labels = np.array([[' '] * cols for _ in range(rows)])
    #kern_str = grid2str(kern, labels, row, col, cfg.vote_size)
    #print(kern_str)
