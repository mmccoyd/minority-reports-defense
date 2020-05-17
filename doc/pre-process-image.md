# Notes on image preprocessing


tf.keras.preprocessing.image.ImageDataGenerator does:
 - zca_whitening:
   - decorolates features to orthogonality.
   - other techniques are PCA Cholesky matrix decomposition
   - zero-phase component analysis (ZCA)
   - ZCA keeps image looking like original
   - https://machinelearningmastery.com/image-augmentation-deep-learning-keras/
   - https://stats.stackexchange.com/questions/117427/what-is-the-difference-between-zca-whitening-and-pca-whitening
 - 