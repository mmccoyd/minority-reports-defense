import os
import contextlib

DEFAULT_FORESTS_BASE = "../../results/forests"
PICKLE_LINK = os.path.join(DEFAULT_FORESTS_BASE, "forest.pkl")

class ForestStore():

  def __init__(self, dir):
    self.directory = dir

    if not os.path.isdir(self.directory):
      os.mkdir(self.directory)

  def save_forest(self, forest, forest_name, metadata={}, rep=-1):
    dir = self._setup_dir(rep)

    pickle_name = os.path.join(dir, forest_name)

    forest.save(pickle_name, metadata=metadata)

    with contextlib.suppress(FileNotFoundError):
      os.remove(PICKLE_LINK)
    os.symlink(pickle_name, PICKLE_LINK)

  def log_results(self, log_name, forest, datasets, results, misclassified, rep=-1):
    feature_names = list(list(datasets.values())[0].dtype.names)[:-2]
    dir = self._setup_dir(rep)

    log_name = os.path.join(dir, log_name)
    log_file = open(log_name, 'w+')
    self.log_evaluation_and_features(log_file, forest, feature_names, results, misclassified)

  def _setup_dir(self, rep):
    if rep >= 0:
      rep_dir = os.path.join(self.directory, str(rep))
      if not os.path.isdir(rep_dir):
        os.mkdir(rep_dir)

      return rep_dir

    return self.directory

  def log_evaluation_and_features(self, log_file, random_forest, features, results, misclassified):
    features_and_importances = zip(features, random_forest.feature_importances_)
    features_and_importances = sorted(features_and_importances, reverse=True)

    # Include the accuracies
    log_file.write("ACCURACIES\n")
    for dataset_name, result in results.items():
      info = "\t".join([dataset_name] + [str(m) for m in result])
      log_file.write(info + "\n")
      print(info)

    # Include the feature importances
    log_file.write("FEATURES\n")
    log_file.write(str(random_forest.n_features_) + "\n")
    for feature, importance in features_and_importances:
      log_file.write("\t".join([feature, str(importance)]) + "\n")
      print(feature, importance)

    # Include the IDs of images that were misclassified
    log_file.write("MISCLASSIFIED\n")
    for img_id in misclassified:
      log_file.write(str(img_id) + "\n")

  def log_data_files(self, log_file, args, attack_dataset, validation_dataset):
    num_attack, num_validation = attack_dataset.shape[0], validation_dataset.shape[0]

    # Include the attack and validation files tested on
    log_file.write("\t".join(["Attack", str(len(args.attack_files)), str(num_attack)]) + "\n")
    for f in args.attack_files:
      log_file.write(str(f) + "\n")

    log_file.write("\t".join(["Validation", str(len(args.val_files)), str(num_validation)]) + "\n")
    for f in args.val_files:
      log_file.write(str(f) + "\n")
