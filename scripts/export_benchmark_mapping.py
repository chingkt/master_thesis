"""Generate the benchmark mapping from the evaluated snapshot."""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl, urlencode, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".cache/reproducible_pipeline/07_final"
THESIS = ROOT / "thesis"
OUTPUT = THESIS / "benchmark"
ALLOWED = set("id type lang format needAccess articleTools filename role doi alt_name download abstract_id file_nro linkid product_id itemId mimeType containerItemId attachType pdir plng article context volume issue page ppdf".split())


def pdf_link(url):
    """Use source link, never a redirect or signed download location."""
    u = urlsplit(url)
    assert u.scheme in ("https", "http") and u.hostname and "." in u.hostname
    assert not u.username and not u.password
    assert not re.search(r"(?i)(;jsessionid|/token/|api[_-]?key|/session/|signature=)", u.path)
    pairs = parse_qsl(u.query, keep_blank_values=True)
    public = [(k, v) for k, v in pairs if k in ALLOWED]
    return urlunsplit((u.scheme, u.netloc, u.path, u.query if pairs == public else urlencode(public), ""))


def rows(name):
    with (BASE / name).open() as stream:
        yield from map(json.loads, stream)


def main():
    hashes = json.loads((THESIS / "evidence/cochrane-rq2-ablation-v1/manifest.json").read_text())["input_files"]
    for name in ("publications.jsonl", "vector_dataset.jsonl", "publication_files.jsonl"):
        if name in hashes:
            with (BASE / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == hashes[name]
    with gzip.open(THESIS / "cochrane-mesh-full-c2-c7-v1-combined/case_metrics.jsonl.gz") as f:
        queries = {d["query_publication_id"]: d for d in map(json.loads, f)}
    owners = {pid: s["study_id"] for s in rows("vector_dataset.jsonl") for pid in s["publication_ids"] if pid != "pmid:27885969"}
    counts = Counter(owners.values())
    pdfs = {r["publication_id"] for r in rows("publication_files.jsonl")}
    assert len(owners) == 100892 and len(counts) == 72545
    assert len(queries) == len({q["source_study_id"] for q in queries.values()}) == 32403
    for pid, q in queries.items():
        assert owners[pid] == q["source_study_id"]
        assert q["expected_study_id"] == (owners[pid] if counts[owners[pid]] > 1 else None)
        assert q["incoming_pdf_available"] == (pid in pdfs)
    result = {}
    for d in rows("publications.jsonl"):
        pid = d["publication_id"]
        if pid not in owners:
            continue
        pmid, doi, trial, pdf = "", "", "", ""
        if pid.startswith("pmid:"):
            pmid = pid[5:]
            assert pmid.isdigit()
            doi = (d.get("doi") or "").strip()
            if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
                doi = ""
            if pid in pdfs:
                assert d["pdf"]["verified"]
                pdf = pdf_link(d["pdf"]["requested_url"])
        else:
            trial = d["url"]
            assert re.fullmatch(r"https://trialsearch\.who\.int/Trial2\.aspx\?TrialID=[a-zA-Z0-9._%+-]+", trial), pid
        assert pid not in result and re.fullmatch("study:[a-f0-9]+", owners[pid])
        result[pid] = (owners[pid], pmid, doi, trial, int(pid in queries), pdf)
    assert set(result) == set(owners)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "study_mapping.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["study_id", "pmid", "doi", "trial_page_url", "is_query", "pdf_source_url"])
        writer.writerows(sorted(result.values()))
    print("Nonempty field counts", [sum(bool(x) for x in col) for col in zip(*result.values())])


if __name__ == "__main__":
    main()
