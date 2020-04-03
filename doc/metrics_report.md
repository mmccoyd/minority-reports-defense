# Metrics

Benign accuracy (BA):
  correct prediction and
  not flag as attack for threshold (for benign images)
 
Certified accuracy (CA):
  correct prediction and
  not flag as attack and
  (attack does not change prediction or
   attack is detected)


Generally model is returning:
 [softmax, alarm float or flag]

Both must be correct for model to be accurate.
We report that for benign images and as certified result for attack images.

To get this we need:
- alarm cutoff
- image:
  - true label
  - grid or non-occlude predicted label
  - max_minority_conf


To compute BA and CA:
