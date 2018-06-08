# Metrics package

Calculates float metrics on predictions but doesn't store.

API takes all-pixel and grid predictions, returns all or added metrics.

# Demo
met_factory = metrics.create_factory()
met_data, met_names = met_factory.get_metrics(all_pixel_preds, grid_preds)

Demonstrated on ../../results/store_base[_attack] by:
$ python -m metrics.main_metrics


# Module roles

init: access to factory

metrics_factory: API entry point for forest and other users
                 feed predictions -> get metrics

all_metrics: imports current metrics and places in dict.


base: baseclass for m_foo files providing metrics  TODO rename m_base

m_foo: Metric classes, each provides one or more metrics


main_metrics: Demo main exercises metrics as a semi test

main_m_foo: Excercise some metric as test


util_metrics: TODO description

