"""Re-provision the pinned model snapshots without relying on moving main branches."""

from huggingface_hub import snapshot_download

JOBS = [
    (
        "openai/clip-vit-base-patch16",
        "57c216476eefef5ab752ec549e440a49ae4ae5f3",
        "assets/clip",
        ["config.json", "pytorch_model.bin", "preprocessor_config.json"],
    ),
    (
        "jingyaogong/MiniMind2-Small",
        "8c0c0de640cd532fee03d329b95a58c56591b5bc",
        "assets/mm",
        ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
    ),
    (
        "AI4Math/MathVista",
        "2b6ad69445fbb5695c9b165475e8decdbeb97747",
        "local/eval",
        ["data/testmini*.parquet"],
    ),
    (
        "hiyouga/geometry3k",
        "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7",
        "local/geometry",
        ["data/*.parquet", "README.md"],
    ),
    (
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "assets/qwen",
        ["*.json", "*.txt", "*.jinja", "*.safetensors", "LICENSE*", "README.md"],
    ),
]
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=["mini", "geometry", "qwen", "all"])
    route = parser.parse_args().route
    for i, (name, revision, folder, patterns) in enumerate(JOBS):
        if (
            i
            not in {
                "mini": (0, 1, 2),
                "geometry": (0, 1, 3),
                "qwen": (3, 4),
                "all": range(5),
            }[route]
        ):
            continue
        snapshot_download(
            name,
            revision=revision,
            repo_type="dataset" if folder.startswith("local/") else "model",
            local_dir=folder,
            allow_patterns=patterns,
            max_workers=2,
        )
