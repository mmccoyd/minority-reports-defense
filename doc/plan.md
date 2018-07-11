Development:

For three sets of models:
Train model on 90% of train/validation data (MNIST 90% of 60k)

Generate:
 - Obscure grids on unseen 10% of train/validation data (MNIST 6016: 10% of 60k)
    - also use as report check on model accuraty
 - Attacks on unseen 10% of train/validation data (properly classified)
 - Obscure grids on attacks

Train random forest on metrics of 90% of obscure grids.

Validate random forest on 10% of obscure metrics


Publication Test:
For each set of models:
Generate:
 - Attacks from test data (properly classified)
 - Obscure grids from test and attacks
Classifiy with random forest
Report attack classification accuracy




Attacks:

It creating attacks, we start from validation or test images
 and target a random label that has the least classification probability.
 