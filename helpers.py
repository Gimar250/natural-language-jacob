"""Helpers for the E2 data pipeline. Imported by the notebook.

All functions are module-level on purpose: joblib pickles worker functions
by reference, which only works for functions defined in an importable
module (notebook cell globals cannot be pickled by worker processes).

Parquet layout contract
-----------------------
- The corpus parquet files (reviews_en.parquet, reviews743.parquet) are
  written with row groups of exactly CHUNK rows (last one shorter).
- Token parts ``part_{i:09d}.parquet`` correspond 1:1 with row group ``i``
  of the corpus file, so parts and metadata stay aligned by position
  (no key join is ever needed).
- Token parts are written with row groups of SLICE rows to bound memory
  in every worker.
"""

import math
import re
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from nltk.tokenize import sent_tokenize
from scipy import sparse
from sklearn.preprocessing import normalize

# lowercase words (optionally with an inner apostrophe) and numbers
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

SLICE = 20_000  # rows per write/decode slice (bounds worker memory)


def tokenize_text(text):
    """Return (tokens, sentences) for one review.

    Pipeline: sentence split (nltk punkt) -> lowercase -> word tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return [], []
    sentences = sent_tokenize(text)
    tokens = [tok for sent in sentences for tok in TOKEN_RE.findall(sent.lower())]
    return tokens, sentences


def part_name(idx):
    return f"part_{idx:09d}.parquet"


def tokenize_part(part_path, source, part_idx, id_col="review_id"):
    """Tokenize row group ``part_idx`` of ``source`` and save it to ``part_path``.

    The part stores one row per review: [id, n_tokens, n_sentences,
    tokens, sentences]. Written slice by slice so worker memory stays
    bounded. Skips work if the part already exists (idempotent resume).
    """
    if part_path.exists():
        return None
    pf = pq.ParquetFile(source)
    t = pf.read_row_group(part_idx, columns=[id_col, "review"])
    ids = t.column(id_col).to_pylist()
    revs = t.column("review").to_pylist()
    schema = pa.schema([
        (id_col, pa.int64()),
        ("n_tokens", pa.int32()),
        ("n_sentences", pa.int32()),
        ("tokens", pa.list_(pa.string())),
        ("sentences", pa.list_(pa.string())),
    ])
    writer = pq.ParquetWriter(part_path, schema)
    for i in range(0, len(revs), SLICE):
        pairs = [tokenize_text(r) for r in revs[i:i + SLICE]]
        writer.write_table(pa.table({
            id_col: ids[i:i + SLICE],
            "n_tokens": [len(p[0]) for p in pairs],
            "n_sentences": [len(p[1]) for p in pairs],
            "tokens": [p[0] for p in pairs],
            "sentences": [p[1] for p in pairs],
        }, schema=schema))
    writer.close()
    return part_path


def count_part(part_path):
    """Return (term_counts, doc_freq, total_tokens, n_docs) for one token part."""
    pf = pq.ParquetFile(part_path)
    terms, docfreq = Counter(), Counter()
    total = n_docs = 0
    for i in range(pf.metadata.num_row_groups):
        toks = pf.read_row_group(i, columns=["tokens"]).to_pydict()["tokens"]
        for r in toks:
            total += len(r)
            c = Counter(r)
            terms.update(c)
            for w in c:
                docfreq[w] += 1
        n_docs += len(toks)
    return terms, docfreq, total, n_docs


def tfidf_part(part_path, out_path, term2ix, idf, n_cols):
    """Build the L2-normalized TF-IDF matrix (raw tf x idf) for one token part.

    Rows are aligned with the review order of the part. Saves the CSR
    arrays as a compressed npz. Skips work if the output exists.
    """
    if out_path.exists():
        return None
    pf = pq.ParquetFile(part_path)
    rows, cols, vals = [], [], []
    off = 0
    for i in range(pf.metadata.num_row_groups):
        toks = pf.read_row_group(i, columns=["tokens"]).to_pydict()["tokens"]
        for k, r in enumerate(toks):
            for w in r:
                j = term2ix.get(w)
                if j is not None:
                    rows.append(off + k)
                    cols.append(j)
                    vals.append(idf[j])
        off += len(toks)
    mat = sparse.csr_matrix(
        (np.asarray(vals, dtype="float32"),
         (np.asarray(rows, dtype="int32"), np.asarray(cols, dtype="int32"))),
        shape=(off, n_cols), dtype="float32",
    )
    if mat.data.size:
        mat = normalize(mat, norm="l2", copy=False)
    np.savez_compressed(out_path, data=mat.data, indices=mat.indices,
                        indptr=mat.indptr, nrows=np.array(off))
    return out_path


def _clean(v):
    """NaN -> empty string for CSV output."""
    if isinstance(v, (float, np.floating)) and math.isnan(v):
        return ""
    return v


def write_final_csv(out_path, meta_path, parts_dir, n_parts, meta_cols, header):
    """Write the final structured CSV, joining metadata and tokens by position.

    Part ``i`` covers row group ``i`` of the metadata parquet (same row
    ranges), so no key join is needed. Each row: meta cols + n_tokens +
    JSON-encoded token list.
    """
    import csv
    import json

    pfm = pq.ParquetFile(meta_path)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(n_parts):
            meta = pfm.read_row_group(i).to_pandas()[meta_cols]
            pfp = pq.ParquetFile(parts_dir / part_name(i))
            pos = 0
            for rg in range(pfp.metadata.num_row_groups):
                nr = pfp.metadata.row_group(rg).num_rows
                toks = pfp.read_row_group(rg, columns=["tokens"]).to_pydict()["tokens"]
                for mrow, r in zip(meta.iloc[pos:pos + nr].itertuples(index=False), toks):
                    w.writerow([_clean(x) for x in mrow] + [len(r), json.dumps(r, ensure_ascii=False)])
                pos += nr
    return out_path
