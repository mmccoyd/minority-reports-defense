# Metrics package

Calculates float metrics on predictions.
- MetricsFactroy: takes predictions, returns all or added metrics.
- MetricsStore: retrieves metrics; and stores them for main_metrics.

```main_metrics [-use-attack]``` creates metrics store with all metrics. 


# Demo
```python
met_factory = metrics.create_factory()
met_data, met_names = met_factory.get_metrics(all_pixel_preds, grid_preds)
```

Demonstrated on ../../results/store_base[_attack] by:
```
$ python -m metrics.main_metrics
```

# Module roles

* External use
  * main_metrics: Creates metrics store using all metrics
  * init: access to factory and store
  * metrics_factory: API entry point for forest and other users.
                     feed predictions -> get metrics, does not store them
  * metrics_store: Access metrics in store
	
* Metrics 
  * m_foo: Metric classes, each provides one or more metrics
  * main_m_foo: Excercise foo metric as test

  * Num grid predictions (Steven) Good separation
	* Second greatest softmax (Steven) Not good separation

  * Unanimous vote (Won) great
	* Search attack size 3 (Won) great

  * cross entropy (Michael) good
	


* Internal details
  * all_metrics: imports current metrics and places in dict.
  * base: baseclass for m_foo files providing metrics  TODO rename m_base
  * util_metrics: TODO description
