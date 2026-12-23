"""Metadata-only recorder health; seal prospective closed raw files after end."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

UTC = timezone.utc
START = datetime(2026, 12, 24, tzinfo=UTC)
END = datetime(2026, 12, 31, tzinfo=UTC)
WARM = datetime(2026, 12, 23, tzinfo=UTC)
FEEDS = ("btc_feed_1", "btc_feed_2")
RAW = re.compile(r"raw_(\d{8}T\d{6}Z)_\d+\.jsonl\.gz$")


def stamp(p):
    m = RAW.fullmatch(p.name)
    if m is None:
        raise ValueError(p.name)
    return datetime.strptime(m[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def candidates(folder):
    return sorted((p for p in folder.glob("raw_*.jsonl.gz") if RAW.fullmatch(p.name)), key=lambda p:(stamp(p),p.name))


def health(root):
    result = {}
    for feed in FEEDS:
        files = candidates(root/feed)
        last = files[-1] if files else None
        st = last.stat() if last else None
        age = time.time()-st.st_mtime if st else None
        result[feed] = dict(segments=len(files), newest=last.name if last else None,
                            newest_mtime_age_seconds=round(age,1) if age is not None else None,
                            newest_bytes=st.st_size if st else None,
                            recently_writing=age is not None and 0 <= age < 120)
    result["free_bytes"] = shutil.disk_usage(root).free
    return result


def sealed_selection(files):
    selected = [p for p in files if WARM <= stamp(p) < END]
    if not selected or not any(stamp(p) >= END for p in files):
        raise ValueError("window not yet sealed by a later segment")
    if stamp(selected[0]) >= START:
        raise ValueError("missing warmup segments")
    return selected


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(root, out):
    private = Path(__file__).resolve().parents[1]/"data"
    if not out.resolve().is_relative_to(private.resolve()):
        raise ValueError("snapshot must stay under ignored repo data/")
    if datetime.now(UTC) < END:
        raise ValueError("prospective window not ended")
    if out.exists() or out.with_name(out.name+".incomplete").exists():
        raise FileExistsError(out)
    stage = out.with_name(out.name+".incomplete")
    stage.mkdir(parents=True)
    meta = {"created_utc":datetime.now(UTC).isoformat(),"start_utc":START.isoformat(),
            "end_utc":END.isoformat(),"warmup_utc":WARM.isoformat(),"feeds":{}}
    for feed in FEEDS:
        inventory = candidates(root/feed)
        files = sealed_selection(inventory)
        (stage/feed).mkdir()
        rows = []
        for f in files:
            before = f.stat()
            target = stage/feed/f.name
            shutil.copyfile(f,target)
            h = digest(target)
            after = f.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or digest(f)!=h:
                raise ValueError(f"source changed: {f.name}")
            rows.append({"name":f.name,"bytes":before.st_size,"sha256":h})
        meta["feeds"][feed] = {"files":rows,"selected_names":[f.name for f in files],
                               "first_next_segment":next(f.name for f in inventory if stamp(f)>=END)}
    (stage/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    stage.rename(out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path.home()/"Library/Application Support/obalpha/data/raw/sessions")
    p.add_argument("--seal",type=Path)
    a=p.parse_args()
    if a.seal:
        seal(a.root,a.seal)
    else:
        print(json.dumps(health(a.root),indent=2))


if __name__=="__main__":
    main()
