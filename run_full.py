"""Ejecuta todos los experimentos completos de E4 en secuencia (GPU unica)."""

import time
import traceback

import e4_helpers as h


def step(name, fn):
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    try:
        out = fn()
        print(f"--- {name} OK en {time.time() - t0:.0f}s", flush=True)
        return out
    except Exception:
        traceback.print_exc()
        print(f"--- {name} FALLO", flush=True)
        return None


step("distilbert fine-tuning", lambda: h.train_distilbert("ft"))
step("distilbert encoder congelado", lambda: h.train_distilbert("frozen"))
step("bigru embeddings congelados", lambda: h.train_bigru("frozen"))
step("bigru embeddings entrenables", lambda: h.train_bigru("trainable", trainable_emb=True))
step("matrices de atencion", lambda: h.attention_examples("ft", n_per_class=2))
step("gpt2 fine-tuning", lambda: h.train_gpt2())
step("gpt2 generacion", lambda: h.generate_gpt2(
    ["The game is", "I have played this game for", "Overall, I would say"],
    samples_per_prompt=3, max_new_tokens=40))
print("\n=== TODO TERMINADO ===", flush=True)
