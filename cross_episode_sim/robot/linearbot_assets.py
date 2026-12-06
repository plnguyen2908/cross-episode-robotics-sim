"""Resolve the published LinearBot model for MuJoCo and offline use."""
import os
from pathlib import Path

REPO_ID = "plnguyen2908/linearbot-assets"
REVISION = "481438691cf98e8452cb7092176bc8904428641b"


def linearbot_asset_dir() -> Path:
    override = os.environ.get("CES_LINEARBOT_DIR")
    if override:
        directory = Path(override).expanduser()
    else:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id=REPO_ID, repo_type="dataset", revision=REVISION,
            allow_patterns=["robots/linearbot/**"],
        )
        directory = Path(snapshot) / "robots" / "linearbot"
    if not (directory / "linearbot_holobase.xml").is_file():
        raise FileNotFoundError(f"LinearBot MJCF missing from {directory}")
    return directory


if __name__ == "__main__":
    print(linearbot_asset_dir())
