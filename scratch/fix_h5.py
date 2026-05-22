import h5py
import json

filepath = r"c:\Users\Hades\Desktop\project\saved_models\cnn_model.h5"

with h5py.File(filepath, "r+") as f:
    model_config_str = f.attrs.get("model_config")
    if model_config_str is not None:
        if isinstance(model_config_str, bytes):
            model_config_str = model_config_str.decode("utf-8")
        
        config = json.loads(model_config_str)
        layers = config.get("config", {}).get("layers", [])
        for layer in layers:
            layer_config = layer.get("config", {})
            if "quantization_config" in layer_config:
                del layer_config["quantization_config"]
                
        new_config_str = json.dumps(config).encode("utf-8")
        f.attrs.modify("model_config", new_config_str)
        print("Fixed model_config")
    else:
        print("No model_config found")
