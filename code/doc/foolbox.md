# Foolbox attacks

- Gradient.py:
  * Gradient and Gradient Sign: increasing epsilon

- IterativeProjectedGradient.py:
  *
  #print('Start images', start_stickers.shape)
  # DEBUG: start image/model
  #print('Benign')
  #print(img_to_str(start_stickers[0], is_255=True))
  #print_pred(model_fb.predictions(start_stickers[0]))



  alg = 'ProjGrad'
  if alg == 'GradSign':
    attack = attacks.GradientSignAttack(model_fb, criterion=criterion)
    return attack(start_stickers[0], label=label, unpack=False,
                  epsilons=10)

  if alg == 'IterGradSign':
    attack = attacks.IterativeGradientSignAttack(model_fb, criterion=criterion)
    return attack(start_stickers[0], label=label, unpack=False,
                  epsilons=10, max_epsilon=1,
                  steps=10)

  if alg == 'BasicIterative':
    attack = attacks.BasicIterativeAttack(model_fb, criterion=criterion)
    return attack(start_stickers[0], label=label, unpack=False,
                  binary_search=True,
                  epsilon=0.9, stepsize=0.1,
                  iterations=10,
                  return_early=False)

  if alg == 'ProjGrad':
    attack = attacks.ProjectedGradientDescent(
      model_fb,
      criterion=criterion,
      distance=foolbox.distances.Linfinity)
    return  attack(start_stickers[0], label=label, unpack=False,
                   binary_search=False,
                   epsilon=2, stepsize=.1,  # default: .3 and 0.01
                   iterations=40,  # default: 40
                   return_early=False)

