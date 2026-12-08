"""Download public threat-intelligence feeds. Collected URLs are never visited."""
from __future__ import annotations
import argparse, csv, io, os, zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

def now():
    return datetime.now(timezone.utc).isoformat()

def get_text(url, headers, timeout=45):
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.content

def normalize_url(value):
    value = (value or "").strip().strip('"').strip("'")
    if not value or value.startswith("#"):
        return None
    if not value.lower().startswith(("http://", "https://")):
        value = "http://" + value
    p = urlparse(value)
    if not p.hostname:
        return None
    return value

def write_rows(name, rows):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
    fields = ["url", "label", "source", "record_type", "label_quality", "collected_at"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {path} ({len(rows)} rows)")
    return path

def collect_openphish(session, cfg):
    content = get_text(cfg["url"], session.headers).decode("utf-8", "replace")
    rows = []
    for line in content.splitlines():
        u = normalize_url(line)
        if u:
            rows.append(dict(url=u, label=1, source="openphish", record_type="phishing",
                             label_quality="feed_reported", collected_at=now()))
    return write_rows("openphish", rows)

def collect_urlhaus(session, cfg):
    content = get_text(cfg["url"], session.headers).decode("utf-8", "replace")
    rows = []
    reader = csv.reader(io.StringIO(content))
    for row in reader:
        if not row or row[0].lstrip().startswith("#") or len(row) < 3:
            continue
        # URLhaus CSV format includes an ID, date-added, URL, and further metadata.
        u = normalize_url(row[2])
        if u:
            rows.append(dict(url=u, label=1, source="urlhaus", record_type="malicious_url",
                             label_quality="feed_reported_malicious_not_phishing_specific", collected_at=now()))
    return write_rows("urlhaus", rows)

def collect_tranco(session, cfg):
    url = os.getenv("TRANCO_DOWNLOAD_URL") or cfg["url"]
    content = get_text(url, session.headers)
    rows = []
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            name = zf.namelist()[0]
            raw = zf.read(name).decode("utf-8", "replace")
    except zipfile.BadZipFile:
        raw = content.decode("utf-8", "replace")
    for line in raw.splitlines():
        parts = line.strip().split(",", 1)
        domain = parts[-1].strip()
        if not domain or domain.lower() == "domain":
            continue
        u = normalize_url("https://" + domain)
        if u:
            rows.append(dict(url=u, label=0, source="tranco", record_type="ranked_domain",
                             label_quality="weak_benign_proxy", collected_at=now()))
    return write_rows("tranco", rows)

def collect_phishtank(session, cfg):
    url = os.getenv("PHISHTANK_FEED_URL") or cfg.get("url")
    if not url:
        raise RuntimeError("Set PHISHTANK_FEED_URL in .env to a permitted PhishTank download URL.")
    content = get_text(url, session.headers).decode("utf-8", "replace")
    rows = []
    reader = csv.DictReader(io.StringIO(content))
    for row in reader:
        u = normalize_url(row.get("url") or row.get("URL"))
        if u:
            rows.append(dict(url=u, label=1, source="phishtank", record_type="phishing",
                             label_quality="feed_verified", collected_at=now()))
    return write_rows("phishtank", rows)

def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="openphish,urlhaus,tranco")
    args = parser.parse_args()
    with (ROOT / "config" / "sources.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["sources"]
    session = requests.Session()
    session.headers.update({"User-Agent": os.getenv("USER_AGENT", "HybridPhishingResearch/1.0")})
    funcs = {"openphish": collect_openphish, "urlhaus": collect_urlhaus,
             "tranco": collect_tranco, "phishtank": collect_phishtank}
    for source in [x.strip().lower() for x in args.sources.split(",") if x.strip()]:
        if source not in funcs:
            print(f"[skip] Unknown source: {source}")
            continue
        try:
            funcs[source](session, cfg[source])
        except Exception as e:
            print(f"[error] {source}: {e}")
    print("Collection complete. Review source terms and label_quality before training.")

if __name__ == "__main__":
    main()
