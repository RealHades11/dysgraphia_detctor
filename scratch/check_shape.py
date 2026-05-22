import h5py
import json

try:
    with h5py.File(r"c:\Users\Hades\Desktop\project\saved_models\cnn_model.h5", "r") as f:
        model_config = f.attrs.get("model_config")
        if model_config is None:
            print("No model config found.")
        else:
            config = json.loads(model_config)
            layers = config.get("config", {}).get("layers", [])
            for layer in layers:
                if layer.get("class_name") in ["InputLayer", "Conv2D"]:
                    print("Layer:", layer.get("class_name"), "Config:", layer.get("config"))
except Exception as e:
    print("Error:", e)
