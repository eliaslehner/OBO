"""Rebuild the frozen C1 archive from independent sources, without a simulator."""
import argparse
import gzip
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SUBMISSION = Path(__file__).resolve().parents[1] / "submission"
SOURCE = SUBMISSION / "source"
ARCHIVE = SUBMISSION / "fabrication.zip"
NAMES = ("LICENSE", "fabrication_policy.py", "policy.py", "combined-7103-2048.npz",
         "target.json", "evaluation-plan.json", "training.json", "report.json", "report.html")
EXPECTED = "93056a60dc1389a8dcdb4cd6e48729672ff04f4641722009224698c71dad263f"


def viewer(raw):
    """Use AtomFab Gym's export conventions with the original fixed cell geometry."""
    report = json.loads(raw)
    report["evaluation_seed"] = str(report["evaluation_seed"])
    report["training"]["evaluation_seed"] = str(report["training"]["evaluation_seed"])
    for records in report["runs"].values():
        for row in records:
            row["episode_seed"] = str(row["episode_seed"])
    payload = {"report": report, "geometry": json.loads((SOURCE / "geometry.json").read_bytes())}
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    name = escape(report["declaration"]["structure"]["name"])
    template = (SOURCE / "viewer.html").read_text(encoding="utf-8")
    return template.replace("{{NAME}}", name).replace("{{DATA}}", data).encode()


def rebuild():
    manifest = json.loads((SUBMISSION / "members.json").read_bytes())
    raw = gzip.decompress((SOURCE / "report.json.gz").read_bytes())
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for name in NAMES:
            if name == "report.json":
                content = raw
            elif name == "report.html":
                content = viewer(raw)
            else:
                content = (SOURCE / name).read_bytes()
            if sha256(content).hexdigest() != manifest[name]:
                raise ValueError(f"Unverified member: {name}")
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=5)
    result = out.getvalue()
    if sha256(result).hexdigest() != EXPECTED:
        raise ValueError("All members match, but compressed bytes differ. Use Python 3.11.15 with zlib 1.3.1.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare in memory without writing.")
    args = parser.parse_args()
    data = rebuild()
    if args.check:
        if ARCHIVE.read_bytes() != data:
            raise ValueError("Published archive differs from rebuilt archive")
    else:
        ARCHIVE.write_bytes(data)
    print(f"{len(NAMES)} verified members. fabrication.zip SHA-256 {EXPECTED}")


if __name__ == "__main__":
    main()
