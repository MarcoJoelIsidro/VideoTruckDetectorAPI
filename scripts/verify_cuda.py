import torch

print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("device count:", torch.cuda.device_count())
    print("device name:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print("total memory (MB):", props.total_memory // (1024 * 1024))
