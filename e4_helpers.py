"""Helpers de la E4: segunda iteracion con Transformers y segunda tarea.

Reutiliza la carga de datos, la particion y las utilidades de E3 (e3_helpers),
de modo que todos los modelos nuevos se evaluan sobre la misma particion
70/15/15 que la primera iteracion.

Experimentos:
- DistilBERT para clasificacion de sentimiento: fine-tuning completo vs.
  encoder congelado, matrices de atencion y politica de umbral unica.
- BiGRU como linea base recurrente (embeddings congelados vs. entrenables),
  que completa la comparacion CNN / recurrente / Transformer.
- GPT-2 fine-tuneado para generacion de texto (segunda tarea de NLP).
"""

import json
import os
import time

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# matplotlib solo para guardar figuras: no necesita pantalla
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import e3_helpers as h3  # noqa: E402
from e3_helpers import (  # noqa: E402
    DATA,
    EMB_DIM,
    L,
    SEED,
    classification_metrics,
    load_reviews,
    make_split,
)

ROOT = h3.ROOT
SMOKE = os.environ.get("E4_SMOKE") == "1"
E4DIR = DATA / ("e4_smoke" if SMOKE else "e4")
E4DIR.mkdir(parents=True, exist_ok=True)

DEVICE = os.environ.get("E4_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
# rejilla sobre probabilidades (en E3 era sobre logits, de ahi -2..3)
THR_GRID = [round(float(t), 2) for t in np.arange(0.05, 0.96, 0.05)]
BATCH_TX = 64          # batch del transformer (cabe en 16 GB)
BATCH_GRU = 256
BATCH_GPT2 = 16

SMOKE_SIZES = {"train": 20_000, "val": 4_000, "test": 4_000}


def save_json(name, obj):
    path = E4DIR / name
    path.write_text(json.dumps(obj, indent=1))
    return path


def _n(split, total):
    """Tamano efectivo de una particion (SMOKE recorta para pruebas rapidas)."""
    return min(SMOKE_SIZES.get(split, total), total) if SMOKE else total


def load_data():
    """DataFrame de E2, particion de E3 y etiquetas binarias."""
    df = load_reviews()
    split_df = make_split(df)
    split_arr = split_df["split"].values
    y = df["voted_up"].values.astype(np.int64)
    return df, split_arr, y


def _class_weight(y):
    """Peso inverso a la frecuencia (mismo tratamiento del desbalance que E3)."""
    n = len(y)
    pos = int(y.sum())
    neg = n - pos
    return torch.tensor([n / (2 * max(neg, 1)), n / (2 * max(pos, 1))],
                        dtype=torch.float32, device=DEVICE)


def _batches(n, batch, rng=None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for s in range(0, n, batch):
        yield order[s:s + batch]


def metrics_at(y, p, thr):
    """Metricas de clasificacion al umbral dado (p es P(positiva))."""
    return classification_metrics(y, (p > thr).astype(np.int8))


def tune_threshold(y, p):
    """Umbral con mejor F1 macro en validacion (misma rejilla para todos)."""
    return max(THR_GRID, key=lambda t: metrics_at(y, p, t)["f1_macro"])


# ---------------------------------------------------------------- DistilBERT


def distilbert_data():
    """Tokeniza cada particion con el tokenizador de DistilBERT y la cachea.

    Devuelve {split: (input_ids, attention_mask, y)} con secuencias de L=128
    (mismo truncado que la CNN de E3)."""
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    df, split_arr, y = load_data()
    out = {}
    for s in ("train", "val", "test"):
        path = E4DIR / f"tok_{s}.npz"
        if path.exists():
            z = np.load(path)
            out[s] = (z["ids"], z["mask"], z["y"])
            continue
        mask = split_arr == s
        texts = df["review"].values[mask]
        enc = tok(list(texts), truncation=True, max_length=L, padding="max_length",
                  return_tensors="np")
        ids = enc["input_ids"].astype(np.int32)
        att = enc["attention_mask"].astype(np.int32)
        ys = y[mask]
        k = _n(s, len(ids))
        ids, att, ys = ids[:k], att[:k], ys[:k]
        np.savez(path, ids=ids, mask=att, y=ys)
        out[s] = (ids, att, ys)
    return out


def _distilbert_probs(model, ids, mask, batch=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            xb = torch.from_numpy(ids[i:i + batch]).to(DEVICE)
            mb = torch.from_numpy(mask[i:i + batch]).to(DEVICE)
            logits = model(input_ids=xb, attention_mask=mb).logits
            outs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(outs)


def load_distilbert(tag, train=False, eager=False):
    """Modelo DistilBERT con los pesos de la E4 (entrenados o base).

    eager=True fuerza atencion eager, necesaria para devolver las matrices de
    pesos (sdpa no las expone)."""
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2,
        attn_implementation="eager" if eager else None)
    path = E4DIR / f"distilbert_{tag}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
    elif not train:
        raise FileNotFoundError(path)
    return model.to(DEVICE)


def train_distilbert(tag="ft", frozen=False, epochs=2, lr=2e-5, batch=BATCH_TX):
    """Entrena DistilBERT en la particion de E3 y guarda metricas y pesos.

    tag="ft": fine-tuning completo; tag="frozen": encoder congelado y solo se
    entrena la cabeza de clasificacion. En ambos casos se guarda el mejor epoch
    por F1 macro en validacion (umbral 0.5) y se reporta test con umbral 0.5 y
    con el umbral elegido en validacion."""
    metrics_path = E4DIR / f"distilbert_{tag}.json"
    state_path = E4DIR / f"distilbert_{tag}.pt"
    if metrics_path.exists() and state_path.exists():
        return json.loads(metrics_path.read_text())

    frozen = frozen or tag == "frozen"  # el tag "frozen" implica congelar
    data = distilbert_data()
    ids_tr, mask_tr, y_tr = data["train"]
    ids_va, mask_va, y_va = data["val"]
    ids_te, mask_te, y_te = data["test"]

    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2).to(DEVICE)
    if frozen:
        for p in model.distilbert.parameters():
            p.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        epochs, lr = 3, 1e-3
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = (len(ids_tr) // batch + 1) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    lossf = nn.CrossEntropyLoss(weight=_class_weight(y_tr))
    rng = np.random.default_rng(SEED)
    history, best = [], {"f1": -1.0, "state": None, "epoch": 0}

    for ep in range(epochs):
        model.train()
        total, t0 = 0.0, time.time()
        for b in _batches(len(ids_tr), batch, rng):
            xb = torch.from_numpy(ids_tr[b]).to(DEVICE)
            mb = torch.from_numpy(mask_tr[b]).to(DEVICE)
            yb = torch.from_numpy(y_tr[b]).to(DEVICE)
            opt.zero_grad()
            loss = lossf(model(input_ids=xb, attention_mask=mb).logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        p_va = _distilbert_probs(model, ids_va, mask_va)
        f1 = metrics_at(y_va, p_va, 0.5)["f1_macro"]
        rec = {"epoch": ep + 1, "loss": round(total / len(ids_tr), 4),
               "val_f1_0.5": f1, "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[{tag}] {rec}")
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": ep + 1,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    torch.save(best["state"], state_path)
    p_va = _distilbert_probs(model, ids_va, mask_va)
    p_te = _distilbert_probs(model, ids_te, mask_te)
    thr = tune_threshold(y_va, p_va)
    res = {
        "config": {"model": "distilbert-base-uncased", "frozen": frozen,
                   "epochs": epochs, "lr": lr, "batch": batch, "max_len": L},
        "history": history,
        "best_epoch": best["epoch"],
        "val": metrics_at(y_va, p_va, 0.5),
        "test": metrics_at(y_te, p_te, 0.5),
        "threshold": thr,
        "val_tuned": metrics_at(y_va, p_va, thr),
        "test_at_val_threshold": metrics_at(y_te, p_te, thr),
    }
    save_json(f"distilbert_{tag}.json", res)
    np.savez(E4DIR / f"probs_distilbert_{tag}.npz",
             val=p_va, test=p_te, y_val=y_va, y_test=y_te)
    return res


def attention_examples(tag="ft", n_per_class=2):
    """Extrae matrices de atencion de DistilBERT en ejemplos de test.

    Elige las reseñas mas confiadas de cada clase segun las probabilidades
    guardadas, promedia las cabezas de cada capa y guarda un npz por ejemplo
    (tokens + matriz media por capa) y las figuras en E4DIR."""
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = load_distilbert(tag, eager=True)
    probs = np.load(E4DIR / f"probs_distilbert_{tag}.npz")
    y_te, p_te = probs["y_test"], probs["test"]
    df, split_arr, _ = load_data()
    texts = df["review"].values[split_arr == "test"]

    chosen = []
    for cls in (0, 1):
        idx = np.where(y_te == cls)[0]
        order = idx[np.argsort(p_te[idx])]
        picked = order[-n_per_class:] if cls == 1 else order[:n_per_class]
        chosen.extend(picked.tolist())

    summary = []
    for i in chosen:
        text = texts[i]
        enc = tok(text, return_tensors="pt", truncation=True, max_length=L)
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        # (capas, cabezas, seq, seq) -> media de cabezas por capa
        att = torch.stack(out.attentions).squeeze(1).mean(1).cpu().numpy()
        ids = enc["input_ids"][0].cpu().numpy()
        tokens = tok.convert_ids_to_tokens(ids)
        np.savez_compressed(E4DIR / f"attention_{tag}_{i}.npz",
                            tokens=np.array(tokens), att=att.astype(np.float32),
                            label=int(y_te[i]), prob=float(p_te[i]))

        # figura 1: atencion del token [CLS] sobre la reseña, por capa
        cls_att = att[:, 0, :]                       # (capas, seq)
        fig, ax = plt.subplots(figsize=(12, 2.6))
        im = ax.imshow(cls_att, aspect="auto", cmap="viridis")
        step = max(1, len(tokens) // 40)
        ax.set_xticks(range(0, len(tokens), step))
        ax.set_xticklabels(tokens[::step], rotation=90, fontsize=6)
        ax.set_yticks(range(att.shape[0]))
        ax.set_yticklabels([f"capa {j + 1}" for j in range(att.shape[0])], fontsize=7)
        ax.set_title(f"[CLS] atencion - test {i} (y={int(y_te[i])}, p={p_te[i]:.3f})",
                     fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.02)
        fig.tight_layout()
        fig.savefig(E4DIR / f"fig_attention_cls_{tag}_{i}.png", dpi=130)
        plt.close(fig)

        # figura 2: matriz completa de la ultima capa, con los tokens en los
        # ejes (fila = token que atiende, columna = token atendido)
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(att[-1], cmap="magma")
        ax.set_xticks(range(0, len(tokens), step))
        ax.set_xticklabels(tokens[::step], rotation=90, fontsize=6)
        ax.set_yticks(range(0, len(tokens), step))
        ax.set_yticklabels(tokens[::step], fontsize=6)
        ax.set_xlabel("token atendido", fontsize=8)
        ax.set_ylabel("token que atiende", fontsize=8)
        ax.set_title(f"atencion media de cabezas, capa {att.shape[0]} - test {i}",
                     fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(E4DIR / f"fig_attention_matrix_{tag}_{i}.png", dpi=130)
        plt.close(fig)

        # resumen: tokens con mas atencion desde [CLS] en cada capa
        top = []
        for layer in range(att.shape[0]):
            order = np.argsort(cls_att[layer])[::-1][:8]
            top.append([tokens[j] for j in order])
        summary.append({"row": int(i), "label": int(y_te[i]), "prob": float(p_te[i]),
                        "n_tokens": int(len(tokens)), "top_cls_per_layer": top})
    save_json(f"attention_summary_{tag}.json", summary)
    return summary


# ---------------------------------------------------------------- BiGRU


class BiGRU(nn.Module):
    """Linea base recurrente: embeddings -> BiGRU -> max-pooling -> logit."""

    def __init__(self, n_tokens, dim, hidden=128, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(n_tokens, dim, padding_idx=0)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.embed(x)
        out, _ = self.gru(h)                  # (B, L, 2*hidden)
        # max-pooling ignorando el padding (id 0): sus estados no son nulos.
        # una reseña vacia no tiene posiciones validas: se deja la primera.
        valid = x != 0
        empty = ~valid.any(1)
        valid[empty, 0] = True
        out = out.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        h = out.max(1).values
        return self.head(self.dropout(h))


def _gru_logits(model, ids, batch=BATCH_GRU):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            xb = torch.from_numpy(ids[i:i + batch]).to(DEVICE)
            outs.append(model(xb).squeeze(1).cpu().numpy())
    return np.concatenate(outs)


def train_bigru(tag="frozen", trainable_emb=False, epochs=2, lr=1e-3, batch=BATCH_GRU):
    """Entrena la BiGRU sobre los ids de Google News de E3.

    tag distingue el experimento; trainable_emb decide si la capa de embeddings
    se actualiza (fine-tuning) o queda congelada, para responder al feedback de
    E3 sobre no haber probado ambos casos."""
    metrics_path = E4DIR / f"bigru_{tag}.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())
    ids = {s: np.load(h3.E3DIR / f"ids_gn_{s}.npz")["x"] for s in ("train", "val", "test")}
    # la particion de ids sigue el orden de reviews743; se recorta igual en smoke
    _, split_arr, y = load_data()
    yb = {s: y[split_arr == s] for s in ("train", "val", "test")}
    for s in ids:
        k = _n(s, len(ids[s]))
        ids[s], yb[s] = ids[s][:k], yb[s][:k]

    emb = np.load(h3.E3DIR / "emb_gn.npz")["w"]
    torch.manual_seed(SEED)
    model = BiGRU(len(emb), EMB_DIM).to(DEVICE)
    with torch.no_grad():
        model.embed.weight.copy_(torch.from_numpy(emb))
    model.embed.weight.requires_grad_(trainable_emb)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        (len(yb["train"]) - yb["train"].sum()) / max(yb["train"].sum(), 1), device=DEVICE))
    y_tr_t = torch.from_numpy(yb["train"].astype(np.float32))
    rng = np.random.default_rng(SEED)
    history = []
    for ep in range(epochs):
        model.train()
        total, t0 = 0.0, time.time()
        for b in _batches(len(ids["train"]), batch, rng):
            xb = torch.from_numpy(ids["train"][b]).to(DEVICE)
            yb_t = y_tr_t[b].to(DEVICE)
            opt.zero_grad()
            loss = lossf(model(xb).squeeze(1), yb_t)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        z_va = _gru_logits(model, ids["val"])
        f1 = metrics_at(yb["val"], 1 / (1 + np.exp(-z_va)), 0.5)["f1_macro"]
        history.append({"epoch": ep + 1, "loss": round(total / len(ids["train"]), 4),
                        "val_f1_0.5": f1, "seconds": round(time.time() - t0, 1)})
        print(f"[bigru-{tag}] {history[-1]}")

    p_va = 1 / (1 + np.exp(-_gru_logits(model, ids["val"])))
    p_te = 1 / (1 + np.exp(-_gru_logits(model, ids["test"])))
    thr = tune_threshold(yb["val"], p_va)
    res = {
        "config": {"trainable_emb": trainable_emb, "epochs": epochs, "lr": lr,
                   "batch": batch, "hidden": 128, "max_len": L},
        "history": history,
        "val": metrics_at(yb["val"], p_va, 0.5),
        "test": metrics_at(yb["test"], p_te, 0.5),
        "threshold": thr,
        "val_tuned": metrics_at(yb["val"], p_va, thr),
        "test_at_val_threshold": metrics_at(yb["test"], p_te, thr),
    }
    save_json(f"bigru_{tag}.json", res)
    np.savez(E4DIR / f"probs_bigru_{tag}.npz", val=p_va, test=p_te,
             y_val=yb["val"], y_test=yb["test"])
    return res


# ---------------------------------------------------------------- GPT-2


def gpt2_data():
    """Tokeniza las reseñas con GPT-2 (L=128, padding = eos) y las cachea."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    df, split_arr, y = load_data()
    out = {}
    for s in ("train", "test"):
        path = E4DIR / f"gpt2_{s}.npz"
        if path.exists():
            z = np.load(path)
            out[s] = (z["ids"], z["mask"], z["y"])
            continue
        mask = split_arr == s
        enc = tok(list(df["review"].values[mask]), truncation=True, max_length=L,
                  padding="max_length", return_tensors="np")
        ids = enc["input_ids"].astype(np.int32)
        att = enc["attention_mask"].astype(np.int32)
        ys = y[mask]
        k = _n(s, len(ids))
        ids, att, ys = ids[:k], att[:k], ys[:k]
        np.savez(path, ids=ids, mask=att, y=ys)
        out[s] = (ids, att, ys)
    return out


def gpt2_perplexity(model, ids, mask, batch=BATCH_GPT2):
    """Perplejidad por token ignorando el padding."""
    model.eval()
    nll, ntok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            xb = torch.from_numpy(ids[i:i + batch]).to(DEVICE)
            mb = torch.from_numpy(mask[i:i + batch]).to(DEVICE)
            logits = model(input_ids=xb, attention_mask=mb).logits
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                  xb[:, 1:].reshape(-1).long(), reduction="none")
            w = mb[:, 1:].reshape(-1).float()
            nll += float((loss * w).sum())
            ntok += int(w.sum())
    return float(np.exp(nll / ntok))


def load_gpt2(finetuned=False):
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    path = E4DIR / "gpt2_ft.pt"
    if finetuned:
        model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(DEVICE)


def train_gpt2(epochs=1, lr=5e-5, batch=BATCH_GPT2, max_train=100_000):
    """Fine-tunea GPT-2 para generacion de reseñas y compara perplejidad.

    Se limita a max_train reseñas de train para que la tarea complementaria no
    compita en coste con la comparacion principal de clasificacion."""
    res_path = E4DIR / "gpt2.json"
    state_path = E4DIR / "gpt2_ft.pt"
    if res_path.exists() and state_path.exists():
        return json.loads(res_path.read_text())
    data = gpt2_data()
    ids_tr, mask_tr, _ = data["train"]
    ids_te, mask_te, y_te = data["test"]
    k = min(max_train if not SMOKE else 2_000, len(ids_tr))
    ids_tr, mask_tr = ids_tr[:k], mask_tr[:k]

    torch.manual_seed(SEED)
    model = load_gpt2(finetuned=False)
    base_ppl = gpt2_perplexity(model, ids_te[:1_000], mask_te[:1_000])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = (len(ids_tr) // batch + 1) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(SEED)
    history = []
    for ep in range(epochs):
        model.train()
        total, t0 = 0.0, time.time()
        for b in _batches(len(ids_tr), batch, rng):
            xb = torch.from_numpy(ids_tr[b]).to(DEVICE)
            mb = torch.from_numpy(mask_tr[b]).to(DEVICE)
            opt.zero_grad()
            labels = xb.long().masked_fill(mb == 0, -100)  # el padding no cuenta
            loss = model(input_ids=xb, attention_mask=mb, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        history.append({"epoch": ep + 1, "loss": round(total / len(ids_tr), 4),
                        "seconds": round(time.time() - t0, 1)})
        print(f"[gpt2] {history[-1]}")
    torch.save(model.state_dict(), state_path)
    ft_ppl = gpt2_perplexity(model, ids_te[:1_000], mask_te[:1_000])
    ppl_pos = gpt2_perplexity(model, ids_te[y_te == 1][:500], mask_te[y_te == 1][:500])
    ppl_neg = gpt2_perplexity(model, ids_te[y_te == 0][:500], mask_te[y_te == 0][:500])
    res = {"config": {"model": "gpt2", "epochs": epochs, "lr": lr, "batch": batch,
                      "max_len": L, "train_reviews": k},
           "history": history, "perplexity_base": base_ppl,
           "perplexity_finetuned": ft_ppl,
           "perplexity_positive": ppl_pos, "perplexity_negative": ppl_neg}
    save_json("gpt2.json", res)
    return res


def generate_gpt2(prompts, samples_per_prompt=3, max_new_tokens=40):
    """Genera texto con GPT-2 base y fine-tuneado para los mismos prompts."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    out = {"prompts": prompts, "base": [], "finetuned": []}
    for finetuned in (False, True):
        model = load_gpt2(finetuned=finetuned)
        model.eval()
        torch.manual_seed(SEED)
        key = "finetuned" if finetuned else "base"
        for prompt in prompts:
            enc = tok(prompt, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                                     do_sample=True, top_p=0.95, temperature=0.9,
                                     num_return_sequences=samples_per_prompt,
                                     pad_token_id=tok.eos_token_id)
            out[key].append([tok.decode(g, skip_special_tokens=True) for g in gen])
    save_json("gpt2_samples.json", out)
    return out
