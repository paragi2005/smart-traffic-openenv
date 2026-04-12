"""
Deploy Smart Traffic Signal Control to Hugging Face Spaces.
Run: python deploy_to_hf.py
Requires: HF_TOKEN environment variable or huggingface-cli login
"""
import os
from huggingface_hub import HfApi, create_repo

HF_USERNAME = "paragi2005"
SPACE_NAME = "smart-traffic-openenv"
REPO_ID = f"{HF_USERNAME}/{SPACE_NAME}"

# Files to upload (exclude dev/local-only files)
FILES_TO_UPLOAD = [
    "environment.py",
    "models.py",
    "server.py",
    "inference.py",
    "app.py",
    "openenv.yaml",
    "requirements.txt",
    "Dockerfile",
    "pyproject.toml",
    "README.md",
    "performance.py",
]

def main():
    api = HfApi()
    
    # Create Space (Docker SDK)
    print(f"Creating HF Space: {REPO_ID} ...")
    try:
        create_repo(
            repo_id=REPO_ID,
            repo_type="space",
            space_sdk="docker",
            exist_ok=True,
        )
        print(f"Space created/exists: https://huggingface.co/spaces/{REPO_ID}")
    except Exception as e:
        print(f"Error creating space: {e}")
        return

    # Upload files
    for fname in FILES_TO_UPLOAD:
        fpath = os.path.join(os.path.dirname(__file__) or ".", fname)
        if os.path.exists(fpath):
            print(f"  Uploading {fname} ...")
            api.upload_file(
                path_or_fileobj=fpath,
                path_in_repo=fname,
                repo_id=REPO_ID,
                repo_type="space",
            )
        else:
            print(f"  SKIP {fname} (not found)")

    print(f"\n✅ Deployed! Visit: https://huggingface.co/spaces/{REPO_ID}")
    print(f"\nIMPORTANT: Go to Settings -> Variables and Secrets and add:")
    print(f"  API_BASE_URL = <your LLM API endpoint>")
    print(f"  MODEL_NAME   = <your model name>")
    print(f"  HF_TOKEN     = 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")


if __name__ == "__main__":
    main()
