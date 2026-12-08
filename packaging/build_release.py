"""Build the wheel and install.sh assets for a tagged GitHub release."""

import argparse
import hashlib
import re
import subprocess
import tempfile
from configparser import ConfigParser
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="GitHub OWNER/REPO serving the release assets")
    parser.add_argument("--out", type=Path, default=Path("dist"))
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repository):
        parser.error("Expected a GitHub OWNER/REPO")
    root = Path(__file__).resolve().parents[1]
    config = ConfigParser()
    config.read(root / "setup.cfg")
    version = config["metadata"]["version"]
    tag = f"v{version}"
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        subprocess.run(["uv", "build", "--wheel", "--out-dir", work, str(root)], check=True)
        wheel, = Path(work).glob("*.whl")
        replacements = {
            "@REPOSITORY@": args.repository,
            "@TAG@": tag,
            "@WHEEL@": wheel.name,
            "@SHA256@": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        }
        script = (root / "packaging/install.sh.in").read_text()
        for key, value in replacements.items():
            script = script.replace(key, value)
        wheel.replace(args.out / wheel.name)
    installer = args.out / "install.sh"
    installer.write_text(script)
    installer.chmod(0o755)
    print(f"Built {tag} assets in {args.out}")


if __name__ == "__main__":
    main()
