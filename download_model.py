from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="public-data/insightface",
    local_dir=".",
    allow_patterns="models/buffalo_l/*"
)

print("Buffalo_L model downloaded successfully!")