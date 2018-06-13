# Order of package use

data: access to images   -> model-store
model: trained model weights  -> model-store

attack: attacks on all pixel model  -> attack-store
        quantification of all pixel model attack success

prediction: grid and all pixel predictons  -> model-store
                                           -> attack-store

  hinton_predict: CNN predict based on prediction grid

metrics: create metrics from predictions -> model|attack-store

  plot: plot stored benign and attack metrics

  forest: create and use metrics for random forest
