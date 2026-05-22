import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import keras
model = keras.models.load_model(r"c:\Users\Hades\Desktop\project\saved_models\cnn_model.h5")
print("Input shape:", model.input_shape)
