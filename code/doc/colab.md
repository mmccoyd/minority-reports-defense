# Loading to colab

# CoLab

- Gives you a virtual machine, that will reset if idle too long, or daily
- Start in /content, can cd w/ os.chdir(). Or within a line w/ !cd && foo.
- Can load/save from Drive w/ colab.drive or GCS w/ !gsutil -m rsync.
- Loose data if change machine type
- Can examine files from side file browser, pops up in sub window

- API: https://stackoverflow.com/questions/50595831/google-colab-api
https://stackoverflow.com/questions/49021464/interface-between-google-colaboratory-and-google-cloud


- https://cloud.google.com/tpu/docs/colabs


# TPU changes needed
- Input(  batch_size=1024   )


# TPU changes

## simple example but no data augmentation.
- https://www.dlology.com/blog/how-to-train-keras-model-x20-times-faster-with-tpu-for-free/

## Co lab simple fashion generator, still no augmentation
https://colab.research.google.com/github/tensorflow/tpu/blob/master/tools/colab/fashion_mnist.ipynb#scrollTo=pWEYmd_hIWg8


# 

	 
* To google drive:
	+ Can mount into VM
  - Slow via rclone, but files eventually (minutes) get there
  * config: nice to set root to some folder: ie: MinorityRep
	* access (within root):
   $ rclone sync code rem-gdrive:code --exclude __pycache__/ --fast-list -P
