import os
from pathlib import Path

import nltk
from dotenv import load_dotenv
from huggingface_hub import snapshot_download


def _ensure_dir(path_value: str) -> None:
    Path(path_value).mkdir(parents=True, exist_ok=True)


def main() -> None:
    load_dotenv()

    hf_home = os.getenv("HF_HOME", ".hf_home")
    transformers_cache = os.getenv("TRANSFORMERS_CACHE", os.path.join(hf_home, "transformers"))
    sentence_cache = os.getenv("SENTENCE_TRANSFORMERS_HOME", os.path.join(hf_home, "sentence_transformers"))
    nltk_data = os.getenv("NLTK_DATA", "nltk_data")
    hf_token = os.getenv("HF_TOKEN") or os.getenv("hf_token")

    for path_value in (hf_home, transformers_cache, sentence_cache, nltk_data):
        _ensure_dir(path_value)

    os.environ["HF_HOME"] = hf_home
    os.environ["TRANSFORMERS_CACHE"] = transformers_cache
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = sentence_cache
    os.environ["NLTK_DATA"] = nltk_data

    print("Preparing local runtime assets...")

    nltk.download("punkt", download_dir=nltk_data, quiet=True)
    nltk.download("punkt_tab", download_dir=nltk_data, quiet=True)

    snapshot_download(
        repo_id="BAAI/bge-large-en-v1.5",
        cache_dir=hf_home,
        token=hf_token,
    )
    snapshot_download(
        repo_id="google/gemma-2-9b-it",
        cache_dir=hf_home,
        token=hf_token,
    )

    Path(".assets_ready").write_text("ok\n", encoding="utf-8")
    print("Runtime assets downloaded and ready.")


if __name__ == "__main__":
    main()
