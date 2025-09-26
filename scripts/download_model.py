from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="microsoft/trocr-large-printed",
    local_dir="./models/trocr-large",
    local_dir_use_symlinks=False
)