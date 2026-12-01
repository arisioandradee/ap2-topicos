"""Metricas complementares na validacao, ao lado da pontuacao privada da submissao tardia.

  python -m src.metricas_validacao --splits <splits.csv> --runs <runs> \
      --pontuacoes results/submissao_tardia/pontuacoes.csv --out results/submissao_tardia/tabela.csv

AUC-ROC, AUC-PR e log-loss ponderada nao usam limiar. Acuracia balanceada e F1 usam ajuste cruzado por
paciente: a validacao e dividida em duas metades de pacientes, o limiar (J de Youden) e escolhido em uma
e medido na outra, e o valor reportado e a media das duas direcoes. Assim o limiar nunca e escolhido nas
imagens em que e medido. A validacao foi usada para escolher epoca e hiperparametros, entao estes numeros
sao otimistas em relacao a um conjunto nunca visto.

Cada linha e a media das tres sementes (com desvio padrao). A linha com sufixo _media3 e a media das
probabilidades das sementes, avaliada como fator separado.
"""
import argparse
import numpy as np, pandas as pd
from .common import SUBTYPES
from . import stats
from .make_report import load_runs, load_preds, aligned

METADES_SEMENTE = 2026


def metades_por_paciente(pacientes, semente=METADES_SEMENTE):
    """Mascara booleana: True para as imagens da primeira metade dos pacientes."""
    unicos = np.unique(np.asarray(pacientes).astype(str))
    sorteio = np.random.default_rng(semente).permutation(unicos)
    primeira = set(sorteio[:len(sorteio) // 2])
    return np.array([str(p) in primeira for p in pacientes])


def metricas_cruzadas(y, p, metade):
    """AUCs na validacao inteira; acuracia balanceada e F1 com o limiar vindo da outra metade."""
    y, p = np.asarray(y), np.asarray(p)
    parciais = []
    for escolhe, mede in ((metade, ~metade), (~metade, metade)):
        limiar = stats.best_threshold_youden(y[escolhe], p[escolhe])
        parciais.append(stats.metrics_any(y[mede], p[mede], limiar))
    saida = stats.metrics_any(y, p)
    for chave in ("bal_acc", "f1"):
        saida[chave] = float(np.mean([m[chave] for m in parciais]))
    return saida


def resumir(va, metade, probs, config, n_boot=1000):
    """probs: lista (uma por semente) de matrizes N x 6 alinhadas com va."""
    y, Y = va["any"].values, va[SUBTYPES].values.astype(float)
    por_semente = []
    for P in probs:
        m = metricas_cruzadas(y, P[:, 0], metade)
        m["logloss_kaggle"] = stats.kaggle_weighted_logloss(Y, P)
        por_semente.append(m)
    linha = {"config": config, "n_sementes": len(probs)}
    for chave in por_semente[0]:
        media, desvio = stats.mean_std_over_seeds([m[chave] for m in por_semente])
        linha["val_" + chave], linha["val_" + chave + "_dp"] = media, desvio
    aucs = [m["auc_roc"] for m in por_semente]
    mediana = int(np.argsort(aucs)[len(aucs) // 2])
    if n_boot:
        _, lo, hi = stats.bootstrap_ci(y, probs[mediana][:, 0], va["PatientID"].values, n_boot=n_boot)
        linha["val_auc_ic_lo"], linha["val_auc_ic_hi"] = lo, hi
    return linha


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--pontuacoes", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.splits)
    va = df[df.split == "val"].reset_index(drop=True)
    metade = metades_por_paciente(va["PatientID"].values)
    notas = pd.read_csv(a.pontuacoes).set_index("config")
    runs = load_runs(a.runs)
    linhas = []
    for config in notas.index:
        base = config[:-len("_media3")] if config.endswith("_media3") else config
        probs = []
        for s in sorted(runs[base]):
            z = load_preds(runs[base][s]["dir"])
            probs.append(aligned(va, z["val_ids"], z["val_prob"]).astype(float))
        if config != base:
            assert len(probs) == 3, "a media exige as tres sementes: " + base
            probs = [np.mean(probs, axis=0)]
        linha = resumir(va, metade, probs, config, a.n_boot)
        linha["kaggle_privada"] = notas.loc[config, "private"]
        linhas.append(linha)
        print(config, "AUC val %.4f | privada %.5f" % (linha["val_auc_roc"], linha["kaggle_privada"]), flush=True)
    pd.DataFrame(linhas).sort_values("kaggle_privada").to_csv(a.out, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
