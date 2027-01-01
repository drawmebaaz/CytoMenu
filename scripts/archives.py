"""Check all seven supplied archives or restore them from their tracked members."""
import argparse
import csv
import hashlib
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "provenance"
FINAL = "CytoMenu_Results"


def records(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(output=None, include_results=False):
    groups = defaultdict(list)
    for row in records(INDEX / "members.csv"):
        groups[row["run"]].append(row)
    info = {r["run"]: r for r in records(INDEX / "archives.csv")}
    require(set(info) == set(groups) and len(info) == 7, "Incomplete archive index")
    if output is not None:
        output.mkdir(exist_ok=True, parents=True)
    for name, rows in groups.items():
        members = {r["member"] for r in rows}
        require(len(members) == len(rows) == int(info[name]["members"]), name)
        restore = output is not None and (name != FINAL or include_results)
        data = []
        for row in rows:
            path = (ROOT / row["source"]).resolve()
            require(path.is_relative_to(ROOT), "Invalid path in the source index")
            content = path.read_bytes()
            require(digest(content) == row["sha256"], f"Checksum mismatch in {path}")
            if restore:
                data.append((row, content))
        print(f"Verified {len(rows):3} members of {name}")
        if restore:
            target = output / (name + ".zip")
            level = 3 if name == FINAL else 6
            with ZipFile(target, "x") as archive:
                for row, content in data:
                    date = datetime.fromisoformat(row["timestamp"]).timetuple()[:6]
                    entry = ZipInfo(row["member"], date)
                    entry.create_system = 3
                    entry.external_attr = 0o100644 << 16
                    archive.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=level)
            with ZipFile(target) as archive:
                require(archive.testzip() is None, f"Corrupt ZIP {target}")
                for row in rows:
                    require(digest(archive.read(row["member"])) == row["sha256"], row["member"])
            exact = digest(target.read_bytes()) == info[name]["sha256"]
            print(f"  Wrote {target} ({'original ZIP digest' if exact else 'verified contents, different ZIP encoding'})")
    for row in records(ROOT / "notebooks/sources.csv"):
        path = ROOT / row["notebook"]
        require(digest(path.read_bytes()) == row["source_sha256"], f"Changed notebook {path}")
    print("All 13 source notebooks match their recorded checksums.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the six training outputs to a new or empty folder")
    parser.add_argument("--include-results", action="store_true", help="Also restore the complete Results ZIP")
    args = parser.parse_args()
    if args.include_results and args.output is None:
        parser.error("--include-results needs --output")
    if args.output is not None and args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty folder to avoid mixing runs")
    check(args.output, args.include_results)
