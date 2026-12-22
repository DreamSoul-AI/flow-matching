"""Offline, read-only Git check. 0 pass, 1 review, 2 invalid/incomplete."""
import argparse
import csv
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import subprocess
import sys


def git(*args, data=None):
    cmd = ["git", "--no-lazy-fetch", "--no-replace-objects", "--no-optional-locks",
           "-c", "core.fsmonitor=false", *args]
    run = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if run.returncode:
        raise ValueError(run.stderr.decode("utf-8", "replace") or f"failed: {args[0]}")
    return run.stdout


def changes(*refs):
    # One read of the index for both object IDs and added lines.
    raw = git("diff", "--raw", "--no-abbrev", "--numstat", "-z", "--no-renames",
              "--no-ext-diff", "--no-textconv", "--ignore-submodules=none",
              "--diff-filter=AMTU", *refs, "--")
    fields = iter(raw.split(b"\0")[:-1])
    objects, lines = {}, {}
    for field in fields:
        if field.startswith(b":"):
            _, mode, old, oid, status = field.split()
            if status == b"U" or mode == b"160000":
                raise ValueError("Unresolved entries or submodule updates require separate review")
            path = next(fields).decode("utf-8")
            if oid != old:
                objects[path] = oid.decode("ascii")
        else:
            added, _, path = field.split(b"\t", 2)
            lines[path.decode("utf-8")] = None if added == b"-" else int(added)
    return {path: (oid, lines[path]) for path, oid in objects.items()}


def commits(base, head):
    if base is None:
        yield "index", changes("--cached")
        return
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("Full candidate history required")
    refs = [git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip().decode()
            for ref in (base, head)]
    history = git("rev-list", "--reverse", "--topo-order", "--parents", "..".join(refs))
    for line in history.decode().splitlines():
        commit, *parents = line.split()
        if not parents:
            raise ValueError("Candidate contains unrelated root")
        rows = changes(parents[0], commit)
        # Changes inherited intact from another parent are checked there already.
        for parent in parents[1:]:
            other = changes(parent, commit)
            rows = {path: item for path, item in rows.items() if path in other}
        yield commit, rows


def inspect(policy, base, head):
    limits = policy["limits"]
    if set(limits) != {"file_bytes", "batch_bytes", "paths", "added_lines"} or any(
            type(n) is not int or n < 1 for n in limits.values()):
        raise ValueError("Invalid limits")
    for key in ("managed", "generated", "sample_tables"):
        if not isinstance(policy[key], list) or not all(
                isinstance(v, str) and v for v in policy[key]):
            raise ValueError(f"Invalid {key}")
    rows = []
    for revision, entries in commits(base, head):
        for path, (oid, added) in entries.items():
            rows.append(dict(revision=revision, path=path, blob=oid, added=added))
    blobs = sorted({row["blob"] for row in rows})
    sizes = {}
    if blobs:
        output = git("cat-file", "--batch-check", data=("\n".join(blobs) + "\n").encode())
        for line in output.decode().splitlines():
            oid, kind, size = line.split()
            if kind != "blob":
                raise ValueError(f"Not a blob: {oid}")
            sizes[oid] = int(size)
    sample_headers = {}
    for row in rows:
        path = row["path"]
        row["bytes"] = sizes[row["blob"]]
        row["reasons"] = []
        pattern = next((p for p in policy["generated"] if fnmatchcase(path.casefold(), p.casefold())), None)
        if path in policy["managed"]:
            row["role"] = "explicitly-managed"
        elif pattern:
            row.update(role="generated", rule=pattern)
            row["reasons"].append("generated")
        else:
            row["role"] = "unclassified"
            sample_table = next((p for p in policy["sample_tables"] if fnmatchcase(path.casefold(), p.casefold())), None)
            if sample_table and row["bytes"] < limits["file_bytes"]:
                oid = row["blob"]
                if oid not in sample_headers:
                    line = git("cat-file", "blob", oid).split(b"\n", 1)[0]
                    header = next(csv.reader([line.decode("utf-8-sig")]))
                    sample_headers[oid] = {column.strip().casefold() for column in header}
                if {"sample", "sample_id", "sample_index"} & sample_headers[oid]:
                    row.update(role="generated", rule=sample_table)
                    row["reasons"].append("sample_rows")
        if row["bytes"] >= limits["file_bytes"]:
            row["reasons"].append("file_bytes")
    counts = dict(paths=len({r["path"] for r in rows}), batch_bytes=sum(sizes.values()),
                  added_lines=sum(r["added"] or 0 for r in rows),
                  binary_events=sum(r["added"] is None for r in rows), unique_blobs=len(sizes))
    reasons = [name for name in ("batch_bytes", "paths", "added_lines") if counts[name] >= limits[name]]
    review = bool(reasons or any(row["reasons"] for row in rows))
    return dict(review=review, limits=limits, totals=counts, batch_reasons=reasons, files=rows,
                next_step="归档明细并保留索引，核实必要例外后按路径明确纳管。超限批次另审，检查全部候选提交。" if review else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--policy", type=Path, default=Path(__file__).resolve().parents[1] / "generated-changes.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--staged", action="store_true")
    group.add_argument("--range", nargs=2, metavar=("BASE", "HEAD"))
    args = parser.parse_args()
    try:
        policy = json.loads(args.policy.read_text(encoding="utf-8-sig"))
        os.chdir(args.repo)
        if git("rev-parse", "--show-prefix").strip():
            raise ValueError("Specify a repository root")
        report = inspect(policy, *(args.range or (None, None)))
    except (KeyError, ValueError, OSError, TypeError, StopIteration, csv.Error) as error:
        print(f"Inspection incomplete: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report["review"])


if __name__ == "__main__":
    sys.exit(main())
