## Copyright (C) 2018 Michael McCoyd <mmccoyd@cs.berkeley.edu>,
##
## This program is licensed under the BSD 2-Clause license,
## contained in the LICENSE file in the root code directory.

"""Exercise restore from metrics store."""

def main():
  print('metrics names', metrics_names)
  print('metrics shape', metrics_data.shape)
  for mets in metrics_data[:NUM_TO_PRINT]:
    print(' '.join(['{:5.2e}'.format(m) for m in mets]))
    
  data, names = metric_store.read_metrics(0)
  print(names)
  print(data[:NUM_TO_PRINT])
    
if __name__ == '__main__':
  main()
