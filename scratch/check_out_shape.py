import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import keras
import numpy as np

model = keras.models.load_model(r"c:\Users\Hades\Desktop\project\saved_models\cnn_model.h5")
x = np.random.rand(1, 64, 128, 1)
pred = model.predict(x)
print("Output shape:", pred.shape)
print("Example pred:", pred)
