#!/bin/bash
# run from code/ $ ./bin/kaggle.sh

# Create archive of src for use on kaggle as 'dataset'

# OS X compact zip done by finder is via ditto.
ditto -c -k src src.zip

# Creates archive with src/* in it.
# when uploaded as dataset to Kaggle, that creates:
# /kaggle/working
#         inputs/src
# 

# tar tgz is not decompressed by Kaggle.
# tar -czf src.tgz --exclude __pycache__ --exclude .DS_Store --exclude *~ src/*

# Zip works but is not small. 
# zip -r -9 src.zip src/*  -x __pycache__ -x .DS_Store -x *~

