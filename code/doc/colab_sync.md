# Laptop -> GCS -> colab

## GCS

Fast, reliable access from colab. Need to rsync into VM.

  * Config rclone:
	  * rclone remote 'rem-gcs'
	  * gcs: create bucket: 'occlude-src'
  ```
  rclone config -> existing remotes
  rclone config file -> location of config file
  ```

  * Sync from laptop:
  ```
  rclone sync code rem-gcs:occlude-src/code --exclude __pycache__/ --fast-list
  ```

  * View in GCS
    - console.cloud.google.com/home?project=occlude-defense
    - console.cloud.google.com/storage/browser/occlude-src?project=occlude-defense

