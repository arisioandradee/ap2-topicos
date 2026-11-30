"""Grade visual de exemplos aumentados (somente imagens do treino), com as mesmas transformacoes do ajuste fino.

  python -m src.grade_aumentos --img_dir <imagens> --splits <splits.csv> --out figures/grade_aumentos.png

Linhas: um corte do treino por subtipo (o primeiro image_id, em ordem alfabetica, que tenha so aquele
subtipo) e um corte sem hemorragia. Colunas: sem aumento, tres sorteios da politica principal e tres da
alternativa. E exibido o canal da janela de cerebro.
"""
import argparse
import pandas as pd
from .common import SUBTYPES
from .data import ImageStore, build_transform


def escolher(df):
    tr = df[df.split == "train"].sort_values("image_id")
    outros = SUBTYPES[1:]
    linhas = []
    for c in ("epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"):
        so = tr[(tr[c] == 1) & (tr[outros].sum(axis=1) == 1)]
        if len(so):
            linhas.append((c, so.image_id.iloc[0]))
    linhas.append(("sem hemorragia", tr[tr["any"] == 0].image_id.iloc[0]))
    return linhas


def grade(img_dir, splits, destino, res=160, semente=2026):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    store = ImageStore(img_dir)
    linhas = escolher(pd.read_csv(splits))
    nomes = {"epidural": "Epidural", "intraparenchymal": "Intraparenq.", "intraventricular": "Intraventric.",
             "subarachnoid": "Subaracn.", "subdural": "Subdural", "sem hemorragia": "Sem hemorragia"}
    colunas = [("none", "Sem aumento")] + [("main", f"Principal {i}") for i in (1, 2, 3)] \
        + [("alt", f"Alternativa {i}") for i in (1, 2, 3)]
    # media 0 e desvio 1: a saida das transformacoes continua em [0, 1] para exibicao
    tf = {p: build_transform(p, p != "none", res, (0, 0, 0), (1, 1, 1)) for p in ("none", "main", "alt")}
    torch.manual_seed(semente)
    fig, ax = plt.subplots(len(linhas), len(colunas), figsize=(1.5 * len(colunas), 1.5 * len(linhas)), squeeze=False)
    for i, (classe, iid) in enumerate(linhas):
        img = store.get(iid)
        for j, (politica, titulo) in enumerate(colunas):
            x = tf[politica](img)[0].clamp(0, 1).numpy()
            ax[i, j].imshow(x, cmap="gray", vmin=0, vmax=1)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(titulo, fontsize=9)
        ax[i, 0].set_ylabel(nomes[classe], fontsize=9)
    plt.tight_layout(pad=0.3)
    fig.savefig(destino, dpi=150); plt.close(fig)
    return linhas


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for classe, iid in grade(a.img_dir, a.splits, a.out):
        print(classe, iid)


if __name__ == "__main__":
    main()
