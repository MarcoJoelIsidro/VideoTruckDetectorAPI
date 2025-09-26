from transformers import VisionEncoderDecoderConfig

path = "./models/trocr-large-printed"  # tu carpeta local
cfg = VisionEncoderDecoderConfig.from_pretrained(path)

# Apagar pooler donde exista
enc = getattr(cfg, "encoder", None)
if enc is not None and hasattr(enc, "add_pooling_layer"):
    enc.add_pooling_layer = False
if hasattr(cfg, "vision_config") and hasattr(cfg.vision_config, "add_pooling_layer"):
    cfg.vision_config.add_pooling_layer = False

cfg.save_pretrained(path)