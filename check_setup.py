# src/check_setup.py
# Purpose: confirm that every library installed correctly.

import sys
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import matplotlib
import seaborn as sns
import sklearn
import flask
import joblib

print("Python      :", sys.version.split()[0])
print("TensorFlow  :", tf.__version__)
print("Keras       :", tf.keras.__version__)
print("NumPy       :", np.__version__)
print("Pandas      :", pd.__version__)
print("OpenCV      :", cv2.__version__)
print("Matplotlib  :", matplotlib.__version__)
print("Seaborn     :", sns.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Flask       :", flask.__version__)
print("Joblib      :", joblib.__version__)
print("GPUs found  :", tf.config.list_physical_devices("GPU"))
print("\nAll libraries imported successfully!")