import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import tf_keras as keras

model = keras.models.load_model(r"c:\Users\Hades\Desktop\project\saved_models\cnn_model.h5")
print("Input shape:", model.input_shape)
