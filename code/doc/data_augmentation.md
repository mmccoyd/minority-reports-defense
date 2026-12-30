

# Imagenette

Images scaled so there shortest side was 218 then center cropped to 218.
The training set mean channel values were then subtracted.
Following [1] except for size.

(normalized)

random horizontal flip



For validation, we do three epochs of the validation set
 with the same random pertibations and croping.




[1] ImageNet Classification with Deep Convolutional Neural Networks


https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks