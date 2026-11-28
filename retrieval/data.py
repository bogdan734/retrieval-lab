import csv
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data")
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass(frozen=True)
class Dataset:
    name: str
    doc_ids: list[str]
    docs: list[str]  # title and text joined, in doc_ids order
    queries: dict[str, str]  # only queries that have test judgements
    qrels: dict[str, dict[str, int]]  # query id -> document id -> graded relevance


def load(name: str) -> Dataset:
    """A BEIR dataset's test split, downloaded once into data/<name>/."""
    root = DATA_DIR / name
    if not root.exists():
        archive = DATA_DIR / f"{name}.zip"
        if not archive.exists():
            DATA_DIR.mkdir(exist_ok=True)
            urllib.request.urlretrieve(URL.format(name=name), archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA_DIR)
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / "test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    queries = {}
    with open(root / "queries.jsonl") as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in qrels:
                queries[q["_id"]] = q["text"]
    doc_ids, docs = [], []
    with open(root / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(d["_id"])
            docs.append(f"{d.get('title', '')}\n{d['text']}".strip())
    return Dataset(name, doc_ids, docs, queries, {q: qrels[q] for q in queries})
