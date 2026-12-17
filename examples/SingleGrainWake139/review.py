"""Record human assessment of the diagnostics, bound to these exact model files."""
import argparse
import hashlib
import json
from pathlib import Path
from common import save


def approve(root, name, note):
    stats = json.loads((root / "analysis" / "validation.json").read_text())[name]
    if not stats.get("validation_passed"):
        raise ValueError("insufficient coverage or unresolved validation errors")
    file = root / "models" / (name + ".npz")
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    if sha != stats["sha256"] or not note.strip():
        raise ValueError("model changed or missing review notes")
    save(file.with_suffix(".review.json"), dict(sha256=sha, notes=note))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=("wake", "pair"))
    p.add_argument(
        "--notes", required=True, help="domain, stability and derivative checks performed"
    )
    a = p.parse_args()
    approve(a.root, a.name, a.notes)
