"""
12_GPU_with_CUDA_supportability_check.py script will be checking that TensorFlowcan use the GPU, 
with intention of accelerating Keras neural network training.

This verification will fail because TensorFlow version is 2.22.0 and microsoft "tensorflow-directml-plugin"
could not be installed, therefore the training will run on CPU.

"""

import os
import tensorflow as tf

# Checking version of tensorflow

print("\n", "The TensorFlow version that is installed in this virtual environment is:", tf.__version__)

# Checking if tensorflow can use GPU - It is assumed that the computer running this project has a NVDIA, CUDA enabled GPU
# However, because TensorFlow version in the virtual environment is 2.22.0, therefore => 2.11, it will return "Num GPUs Available:  0"

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# Attempting to install microsoft "tensorflow-directml-plugin" for rectifying tensorflow version issue
# fails with an error indicating "No matching distribution found for tensorflow-directml-plugin"
# Link: https://github.com/microsoft/tensorflow-directml-plugin#tensorflow-directml-plugin-

os.system("pip install tensorflow-directml-plugin")
