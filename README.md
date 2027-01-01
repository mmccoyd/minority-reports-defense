# Minority Reports Defense: Defending Against Adversarial Patches

This is the research code for our AI paper 
on defending image classifiers against adversarial patch attacks:

Michael McCoyd, Won Park, Steven Chen, Neil Shah, Ryan Roggenkemper,
Minjune Hwang, Jason Xinyu Liu, and David Wagner.
"[Minority Reports Defense: Defending Against Adversarial Patches](
https://people.eecs.berkeley.edu/~daw/papers/minority-simla20.pdf)."
Security in Machine Learning and its Applications (SiMLA) workshop,
in *Applied Cryptography and Network Security Workshops, ACNS 2020*,
LNCS 12418, pages 564-582. Springer, October 2020.
[doi:10.1007/978-3-030-61638-0_31](
https://doi.org/10.1007/978-3-030-61638-0_31)

An earlier preprint is on [arXiv:2004.13799](https://arxiv.org/abs/2004.13799).

## Abstract

> Deep learning image classification is widely used yet is vulnerable
> to adversarial attack, which can change the computer classification
> without changing how humans classify the image. This is possible even
> if the attacker changes just a small patch of the image. We propose a
> defense against patch attacks based on partially occluding the image
> around each candidate patch location, so that a few occlusions each
> completely hide the patch. We demonstrate on CIFAR-10, Fashion MNIST,
> and MNIST that our defense provides certified security against patch
> attacks of a certain size. For CIFAR-10 and a 5 × 5 patch, we can provide
> certify accuracy for 43.8% of images, at a cost of only 1.6% in clean
> image accuracy compared to the architecture we defend or a cost of 0.1%
> compared to our training of that architecture, and a 0.2% false positive
> rate.

## Method

Our scheme works by occluding different portions of the image and
analyzing the predictions made by the classifier on these occluded images.
For this example, a multicolored square in the image's lower right represents
an adversarial patch.

We occlude part of the image with a grey square, then classify these occluded
images. Here the 3rd and 4th predictions in the 4th row will be unaffected by this
attack. Our actual defense ensures that any attack will be fully occluded by a 3 × 3
grid of predictions, instead of the 1 × 2 grid shown here.

<img src="img/obscured_grid.png" 
alt="Four by four grid of duplicate images of a dog.
Each with an identical square patch of many colors in the lower right spot.
A grey square occludes different portions of each image.
All but three images have a caption of truck.
One image where the colored patch is partially occluded has a caption of bird.
The two images in the lower right have the colored patch fully occluded
and have a caption of dog."
width="660">

## Code

This is the working research code,
still in a scratch and inconsistent state.
Working the defense experiments took manual mechanical transfer
of data between experiment phases.
It wasn't an automated end-to-end process.
See [code/README.md](code/README.md) for how it was run.

## License

BSD 2-Clause, copyright the authors; see [LICENSE](LICENSE).

Three files are from TensorFlow and are under the Apache License 2.0;
see [code/LICENSE-APACHE](code/LICENSE-APACHE). 
Each has its original header and a modification note:

-   `code/src/client_model/imagenette/efficientnet_conv.py`
-   `code/src/client_model/imagenette/test/not_test_main.py`
-   `code/src/client_model/sparselayers.py`
