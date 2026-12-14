"""Helpers para los experimentos de sentimiento (E3). Importado por el cuaderno."""

import json
import math
import os
import pickle
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse
import torch
from gensim.models import KeyedVectors, Word2Vec
from nltk.sentiment.vader import SentimentIntensityAnalyzer as VaderSentiment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler, normalize
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "data" / "models"
TFIDF743 = DATA / "tfidf_743"
TFIDF743.mkdir(parents=True, exist_ok=True)

L = 128          # maximo de tokens por reseña
EMB_DIM = 300    # dimension de los embeddings
SEED = 42
N_JOBS = 8
BATCH = 512

SMOKE = os.environ.get("E3_SMOKE") == "1"
E3DIR = DATA / ("e3_smoke" if SMOKE else "e3")
E3DIR.mkdir(parents=True, exist_ok=True)

# misma tokenizacion que en E2
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def save_json(name, obj):
    path = E3DIR / name
    path.write_text(json.dumps(obj, indent=1))
    return path


# ---------------------------------------------------------------- datos


def load_reviews():
    """DataFrame con las columnas de reviews743, en el orden de filas del parquet."""
    cols = ["rid", "price", "review", "voted_up", "author_playtime_forever"]
    return pq.read_table(DATA / "reviews743.parquet", columns=cols).to_pandas()


def make_split(df):
    """Particion stratificada 70/15/15 por etiqueta (determinista). Guarda split.parquet."""
    path = E3DIR / "split.parquet"
    if path.exists():
        return pq.read_table(path).to_pandas()
    labels = df["voted_up"].values
    split = np.empty(len(df), dtype=object)
    rng = np.random.default_rng(SEED)
    for lab in (0, 1):
        idx = np.where(labels == lab)[0]
        order = rng.permutation(idx)
        n_tr, n_va = int(0.7 * len(order)), int(0.15 * len(order))
        split[order[:n_tr]] = "train"
        split[order[n_tr:n_tr + n_va]] = "val"
        split[order[n_tr + n_va:]] = "test"
    out = pd.DataFrame({"rid": df["rid"].values, "split": split})
    out.to_parquet(path)
    return out


# ---------------------------------------------------------------- VADER


def _vader_chunk(texts):
    vs = VaderSentiment()
    out = np.empty(len(texts), dtype=np.int8)
    for i, text in enumerate(texts):
        out[i] = 1 if vs.polarity_scores(text)["compound"] > 0 else 0
    return out


def run_vader(df):
    """Polaridad VADER de cada reseña, en chunks paralelos. Guarda vader.parquet."""
    path = E3DIR / "vader.parquet"
    if path.exists():
        return pq.read_table(path).to_pandas()
    texts = df["review"].values
    chunks = [texts[i:i + 50_000] for i in range(0, len(texts), 50_000)]
    preds = np.concatenate(joblib.Parallel(n_jobs=N_JOBS, backend="loky")(
        joblib.delayed(_vader_chunk)(c) for c in chunks))
    out = pd.DataFrame({"rid": df["rid"].values, "pred": preds})
    out.to_parquet(path)
    return out


# ---------------------------------------------------------------- metricas


def classification_metrics(y_true, y_pred):
    """Accuracy y precision/recall/f1 por clase (0 = negativa, 1 = positiva)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    res = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for metric, name in ((precision_score, "precision"), (recall_score, "recall"), (f1_score, "f1")):
        for label, v in zip((0, 1), metric(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)):
            res[f"{name}_{label}"] = float(v)
    res["f1_macro"] = float(f1_score(y_true, y_pred, average="macro"))
    return {k: round(v, 4) for k, v in res.items()}


# ---------------------------------------------------------------- TF-IDF y shallow


def build_tfidf_743(max_terms=100_000):
    """Construye TF-IDF (L2-normalizado) del corpus 743, una parte por grupo de
    filas de reviews743.parquet. El vocabulario se filtra con los mismos criterios
    que en E2 (100 <= df <= 0.9*N, top max_terms por frecuencia). Usa el paso de
    conteo de E2 (counts_743.pkl) y las porciones tokenizadas. No hace nada si
    ya existe la salida (meta.pkl)."""
    meta_path = TFIDF743 / "meta.pkl"
    if meta_path.exists():
        return
    c = pickle.load(open(DATA / "counts_743.pkl", "rb"))
    term_counts, doc_freq, n_docs = c["term_counts"], c["doc_freq"], c["n_docs"]
    cand = [t for t, d in doc_freq.items() if 100 <= d <= 0.9 * n_docs]
    cand.sort(key=term_counts.get, reverse=True)
    terms = cand[:max_terms]
    term2ix = {t: i for i, t in enumerate(terms)}
    idf = np.array([math.log((1 + n_docs) / (1 + doc_freq[t])) + 1
                    for t in terms], dtype=np.float32)
    n_cols = len(terms)
    n_parts = pq.ParquetFile(DATA / "reviews743.parquet").metadata.num_row_groups
    for i in range(n_parts):
        out_path = TFIDF743 / f"part_{i:09d}.npz"
        if out_path.exists():
            continue
        pf = pq.ParquetFile(DATA / "parts_743" / f"part_{i:09d}.parquet")
        rows, cols, vals = [], [], []
        off = 0
        for rg in range(pf.metadata.num_row_groups):
            toks = pf.read_row_group(rg, columns=["tokens"]).to_pydict()["tokens"]
            for k, r in enumerate(toks):
                for w in r:
                    j = term2ix.get(w)
                    if j is not None:
                        rows.append(off + k)
                        cols.append(j)
                        vals.append(idf[j])
            off += len(toks)
        mat = scipy.sparse.csr_matrix(
            (np.asarray(vals, dtype="float32"),
             (np.asarray(rows, dtype="int32"), np.asarray(cols, dtype="int32"))),
            shape=(off, n_cols), dtype="float32")
        if mat.data.size:
            mat = normalize(mat, norm="l2", copy=False)
        scipy.sparse.save_npz(out_path, mat)
    pickle.dump({"term2ix": term2ix, "idf": idf, "n_cols": n_cols, "n_docs": n_docs},
                open(meta_path, "wb"))


def load_tfidf():
    """Apila las matrices CSR TF-IDF del corpus 743 en el orden de grupos de filas."""
    n_parts = pq.ParquetFile(DATA / "reviews743.parquet").metadata.num_row_groups
    mats = [scipy.sparse.load_npz(TFIDF743 / f"part_{i:09d}.npz") for i in range(n_parts)]
    return scipy.sparse.vstack(mats, format="csr")


def run_classifier(name, fit_fn, X, y, split_arr, meta_cols=None, **fit_kw):
    """Entrena un clasificador en train y reporta en val y test. Guarda json."""
    mask_tr, mask_va, mask_te = (split_arr == s for s in ("train", "val", "test"))
    X_tr, X_va, X_te = X[mask_tr], X[mask_va], X[mask_te]
    y_tr, y_va, y_te = y[mask_tr], y[mask_va], y[mask_te]
    if meta_cols is not None:
        scaler = StandardScaler()
        m_tr = scaler.fit_transform(meta_cols[mask_tr])
        m_va = scaler.transform(meta_cols[mask_va])
        m_te = scaler.transform(meta_cols[mask_te])
        X_tr = scipy.sparse.hstack([X_tr, np.asmatrix(m_tr)])
        X_va = scipy.sparse.hstack([X_va, np.asmatrix(m_va)])
        X_te = scipy.sparse.hstack([X_te, np.asmatrix(m_te)])
    clf = fit_fn(X_tr, y_tr, **fit_kw)
    res = {
        "val": classification_metrics(y_va, clf.predict(X_va)),
        "test": classification_metrics(y_te, clf.predict(X_te)),
    }
    save_json(f"shallow_{name}.json", res)
    return res


def fit_logreg(X, y, **kw):
    return LogisticRegression(solver="liblinear", class_weight="balanced",
                              max_iter=1000, random_state=SEED).fit(X, y)


def fit_nb(X, y, alpha=1.0):
    return MultinomialNB(alpha=alpha).fit(X, y)


# ---------------------------------------------------------------- Word2Vec


def read_sentences():
    """Iterador con la lista de tokens de cada reseña del corpus 743."""
    n_parts = pq.ParquetFile(DATA / "reviews743.parquet").metadata.num_row_groups
    for i in range(n_parts):
        t = pq.read_table(DATA / "parts_743" / f"part_{i:09d}.parquet", columns=["tokens"])
        yield from t.column("tokens").to_pylist()


def corpus_vocab():
    """Vocabulario unico del corpus 743 (lista ordenada de tokens)."""
    vocab = set()
    for toks in read_sentences():
        vocab.update(toks)
    return sorted(vocab)


def fine_tune_gnews():
    """Continúa el Word2Vec GoogleNews preentrenado sobre el corpus Steam 743.

    Se construye un Word2Vec con la capa de pesos preentrenada (wv y syn1neg)
    y se entrena una época adicional (sg): los pesos de Google News se
    actualizan (no se congelan) y se añaden vectores para los términos del
    corpus ausentes en el modelo, con al menos 5 apariciones (min_count=5).
    El resultado se guarda en formato word2vec binario (solo los vectores)."""
    path = MODELS / "w2v_gnews_ft.bin"
    if path.exists():
        return
    n_sentences = pq.ParquetFile(DATA / "reviews743.parquet").metadata.num_rows
    kv = KeyedVectors.load(str(MODELS / "gnews300_kv.bin"))
    model = Word2Vec(vector_size=EMB_DIM, sg=1, workers=N_JOBS)
    model.wv = kv
    model.syn1neg = kv.vectors.copy()
    model.build_vocab(read_sentences(), update=True)
    model.train(read_sentences(), total_examples=n_sentences, epochs=1)
    model.wv.save_word2vec_format(path, binary=True)


def build_token_map(kv, vocab, tag):
    """Token -> indice local; OOV -> 0 (pad). Guarda la matriz de pesos y el mapa."""
    emb_path = E3DIR / f"emb_{tag}.npz"
    map_path = E3DIR / f"token2ix_{tag}.pkl"
    if emb_path.exists() and map_path.exists():
        return np.load(emb_path)["w"], joblib.load(map_path)
    n = len(vocab) + 1
    emb = np.zeros((n, EMB_DIM), dtype=np.float32)
    oov = 0
    token2ix = {}
    for i, tok in enumerate(vocab):
        if tok in kv:
            j = i + 1
            token2ix[tok] = j
            emb[j] = kv[tok]
        else:
            token2ix[tok] = 0
            oov += 1
    np.savez_compressed(emb_path, w=emb)
    joblib.dump(token2ix, map_path)
    # tasa OOV sobre todos los tokens del corpus
    total, missed = 0, 0
    for toks in read_sentences():
        total += len(toks)
        missed += sum(1 for t in toks if token2ix[t] == 0)
    stats = {"oov_tokens": oov, "oov_vocabulary": oov / len(vocab),
             "oov_token_rate": missed / total}
    save_json(f"emb_stats_{tag}.json", stats)
    return emb, token2ix


def reviews_to_ids(texts, token2ix):
    """Worker: chunk de reseñas -> matriz (n, L) de indices int32 (OOV -> 0)."""
    out = np.zeros((len(texts), L), dtype=np.int32)
    for i, text in enumerate(texts):
        for j, tok in enumerate(TOKEN_RE.findall(text.lower())[:L]):
            out[i, j] = token2ix[tok]
    return out


def build_ids(df, split_arr, token2ix, tag):
    """Construye y guarda las matrices de indices de train/val/test para un embedding."""
    parts = {}
    for s in ("train", "val", "test"):
        path = E3DIR / f"ids_{tag}_{s}.npz"
        if path.exists():
            parts[s] = np.load(path)["x"]
            continue
        texts = df["review"].values[split_arr == s]
        chunks = [texts[i:i + 100_000] for i in range(0, len(texts), 100_000)]
        parts[s] = np.concatenate(joblib.Parallel(n_jobs=N_JOBS, backend="loky")(
            joblib.delayed(reviews_to_ids)(c, token2ix) for c in chunks))
        np.savez_compressed(path, x=parts[s])
    return parts


# ---------------------------------------------------------------- CNN


class TextCNN(nn.Module):
    """CNN 1D sobre embeddings; pooling max o por atención.

    Atención (D2), tipo *hierarchical attention* (Yang et al., 2016) sobre las
    salidas de la convolución h_i:
        u_i = tanh(W h_i + b)          W: matriz (F x F) aprendible
        s_i = w^T u_i                  w: vector de contexto aprendible
        a_i = softmax(s_i)             solo sobre posiciones que no son padding
        h   = sum_i a_i h_i
    Corrección de la entrega final: la versión entregada en E3 sumaba las
    componentes de tanh(W h_i) en lugar de proyectarlas con un vector de
    contexto aprendible w, y el softmax incluía el padding."""

    def __init__(self, n_tokens, dim, filters, kernel, dropout, attention=False):
        super().__init__()
        self.kernel = kernel
        self.embed = nn.Embedding(n_tokens, dim, padding_idx=0)
        self.conv = nn.Conv1d(dim, filters, kernel)
        if attention:
            self.u = nn.Linear(filters, filters)          # W y b
            self.w = nn.Linear(filters, 1, bias=False)    # vector de contexto w
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(filters, 1)

    def attention_weights(self, x):
        """Pesos de atención a_i (B, L-k+1) y salidas de la convolución."""
        h = F.relu(self.conv(self.embed(x).transpose(1, 2)))   # (B, F, L')
        ht = h.transpose(1, 2)                                  # (B, L', F)
        s = self.w(torch.tanh(self.u(ht))).squeeze(2)           # (B, L')
        # padding = los ceros finales (un OOV a mitad de reseña tambien vale 0,
        # pero su ventana sigue siendo texto real). La ventana i es valida si
        # queda algun token no nulo en la posicion i o despues.
        nz = (x != 0).int()
        valid = torch.flip(torch.cummax(torch.flip(nz, [1]), 1).values, [1]).bool()
        valid = valid[:, :ht.shape[1]].clone()
        valid[~valid.any(1), 0] = True       # reseña vacia: primera posicion
        a = F.softmax(s.masked_fill(~valid, float("-inf")), dim=1)
        return a, ht

    def forward(self, x):
        if hasattr(self, "u"):
            a, ht = self.attention_weights(x)
            h = (ht * a.unsqueeze(2)).sum(1)                    # (B, F)
        else:
            h = F.relu(self.conv(self.embed(x).transpose(1, 2))).max(2).values
        return self.head(self.dropout(h))                       # (B, 1)


THR_GRID = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]


def _logits(model, X, device, batch=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            outs.append(model(xb).squeeze(1).cpu().numpy())
    return np.concatenate(outs)


def _metrics_at(y, z, thr):
    return classification_metrics(y, (z > thr).astype(np.int8))


def train_text_cnn(X_tr, X_va, X_te, y_tr, y_va, y_te, emb, cfg, epochs, device, tag,
                   trainable_emb=False):
    """Entrena una TextCNN y guarda las metricas en json (y los pesos en .pt).

    trainable_emb=False: embeddings congelados (solo se aprende la CNN);
    True: la capa de embeddings tambien se actualiza (fine-tuning de los
    vectores dentro de la red). Si el json ya existe se devuelve sin entrenar."""
    out_path = E3DIR / f"deep_{tag}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())
    torch.manual_seed(SEED)
    model = TextCNN(len(emb), EMB_DIM, cfg["filters"], cfg["kernel"],
                    cfg["dropout"], cfg.get("attention", False))
    with torch.no_grad():
        model.embed.weight.copy_(torch.from_numpy(emb))
    model.embed.weight.requires_grad_(trainable_emb)
    model.to(device)
    pos, neg = int(y_tr.sum()), len(y_tr) - int(y_tr.sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1), device=device))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    last = None
    for ep in range(epochs):
        model.train()
        order = np.random.default_rng(SEED + ep).permutation(len(X_tr))
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            xb = torch.from_numpy(X_tr[b]).to(device)
            yb = y_tr_t[b].to(device)
            opt.zero_grad()
            loss = lossf(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
        z_va = _logits(model, X_va, device)
        z_te = _logits(model, X_te, device)
        thr = max(THR_GRID, key=lambda t: _metrics_at(y_va, z_va, t)["f1_macro"])
        # umbral fijo 0,5 (logit 0) igual que los modelos shallow; el elegido en
        # validacion se guarda aparte como metrica secundaria
        last = {
            "threshold": thr,
            "val": _metrics_at(y_va, z_va, 0.0),
            "test": _metrics_at(y_te, z_te, 0.0),
            "val_tuned": _metrics_at(y_va, z_va, thr),
            "test_at_val_threshold": _metrics_at(y_te, z_te, thr),
        }
    res = {"config": cfg, "epochs": epochs, "trainable_emb": trainable_emb, **last}
    save_json(f"deep_{tag}.json", res)
    if "grid" not in tag:
        # pesos para inspeccionar la atencion; con embeddings congelados no se
        # guarda la matriz de embeddings (230k x 300), que ya esta en emb_*.npz
        state = {k: v.cpu() for k, v in model.state_dict().items()
                 if trainable_emb or not k.startswith("embed")}
        torch.save(state, E3DIR / f"deep_{tag}.pt")
    return res


def load_text_cnn(tag, emb, cfg, device="cpu"):
    """Reconstruye una TextCNN guardada por train_text_cnn."""
    model = TextCNN(len(emb), EMB_DIM, cfg["filters"], cfg["kernel"],
                    cfg["dropout"], cfg.get("attention", False))
    with torch.no_grad():
        model.embed.weight.copy_(torch.from_numpy(emb))
    model.load_state_dict(torch.load(E3DIR / f"deep_{tag}.pt", map_location="cpu"),
                          strict=False)
    return model.to(device).eval()


def cnn_attention_example(model, text, token2ix, device="cpu"):
    """Pesos de atencion de la CNN D2 sobre una reseña.

    Devuelve (tokens, pesos): el peso de cada ventana de `kernel` tokens se
    asigna a la palabra con la que empieza la ventana."""
    toks = TOKEN_RE.findall(text.lower())[:L]
    ids = np.zeros((1, L), dtype=np.int32)
    for j, t in enumerate(toks):
        ids[0, j] = token2ix.get(t, 0)
    with torch.no_grad():
        a, _ = model.attention_weights(torch.from_numpy(ids).to(device))
    a = a[0].cpu().numpy()
    n = min(len(toks), len(a))
    return toks[:n], a[:n]


def grid_search(X_tr, X_va, X_te, y_tr, y_va, y_te, emb, grid, epochs, device, tag):
    """Busca la mejor config en val (1 epoca cada una) y la devuelve."""
    results = []
    for i, cfg in enumerate(grid):
        res = train_text_cnn(X_tr, X_va, X_te, y_tr, y_va, y_te, emb, cfg,
                             epochs, device, f"{tag}_grid{i}")
        results.append({**cfg, "val_f1_macro": res["val"]["f1_macro"]})
    save_json(f"{tag}_grid.json", results)
    best = max(results, key=lambda r: r["val_f1_macro"])
    return best
