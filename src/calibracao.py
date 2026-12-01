"""Calibracao das probabilidades: ajustada na VALIDACAO e medida no teste interno.

  python -m src.calibracao --splits <splits.csv> --runs <runs> --out results/tables

Analise adicional, feita depois da submissao tardia, para testar se a calibracao explica a log-loss
dos extratores congelados. Definido antes de calcular qualquer resultado calibrado:
  platt        : principal. p' = sigmoide(a * logit(p) + b), com (a, b) por saida (6 saidas).
  temperatura  : comparacao. p' = sigmoide(logit(p) / T), com um unico T para as 6 saidas.
Os dois sao ajustados por semente, com todas as imagens da validacao, e aplicados a todas as
configuracoes, inclusive os baselines. A metrica e a log-loss ponderada do desafio no teste interno.
Como as duas transformacoes sao crescentes quando a > 0, elas nao mudam a AUC.

Saidas: calibracao.csv (por configuracao) e calibracao_pareada.csv (cada congelado calibrado contra o
HOG + RF calibrado, bootstrap pareado por paciente sobre a media das probabilidades das sementes).
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from .common import SUBTYPES
from . import stats
from .make_report import load_runs, load_preds, aligned

EPS = 1e-7


def logito(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def _perda(z, y):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def ajustar_platt_coluna(z, y, iteracoes=100):
    """Regressao logistica de uma variavel por Newton com busca de passo. Devolve (a, b)."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    prev = np.clip(y.mean(), EPS, 1 - EPS)
    if z.std() < 1e-6:  # saida constante (subtipos do HOG + RF): so o nivel pode ser ajustado
        return 0.0, float(np.log(prev / (1 - prev)))
    centro, escala = z.mean(), z.std()
    x = (z - centro) / escala
    w = np.array([0.0, np.log(prev / (1 - prev))])
    atual = _perda(w[0] * x + w[1], y)
    for _ in range(iteracoes):
        p = sigmoide(w[0] * x + w[1])
        g = np.array([np.mean((p - y) * x), np.mean(p - y)])
        s = p * (1 - p)
        H = np.array([[np.mean(s * x * x), np.mean(s * x)], [np.mean(s * x), np.mean(s)]])
        passo = np.linalg.solve(H + 1e-10 * np.eye(2), g)
        t = 1.0
        while t > 1e-6:
            novo = _perda((w[0] - t * passo[0]) * x + (w[1] - t * passo[1]), y)
            if novo <= atual:
                break
            t /= 2
        if t <= 1e-6 or atual - novo < 1e-12:
            break
        w, atual = w - t * passo, novo
    return float(w[0] / escala), float(w[1] - w[0] * centro / escala)


def ajustar_platt(P, Y):
    return [ajustar_platt_coluna(logito(P[:, j]), Y[:, j]) for j in range(P.shape[1])]


def aplicar_platt(P, params):
    return np.stack([sigmoide(a * logito(P[:, j]) + b) for j, (a, b) in enumerate(params)], 1)


def ajustar_temperatura(P, Y):
    Z = logito(P)
    r = minimize_scalar(lambda u: stats.kaggle_weighted_logloss(Y, sigmoide(Z / np.exp(u))),
                        bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def aplicar_temperatura(P, T):
    return sigmoide(logito(P) / T)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.splits)
    va, te = df[df.split == "val"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    Yv, Yt = va[SUBTYPES].values.astype(float), te[SUBTYPES].values.astype(float)
    runs = load_runs(a.runs)
    linhas, calibradas = [], {}
    for config, sementes in runs.items():
        por_semente, soma = [], 0
        for s in sorted(sementes):
            z = load_preds(sementes[s]["dir"])
            Pv = aligned(va, z["val_ids"], z["val_prob"]).astype(float)
            Pt = aligned(te, z["test_ids"], z["test_prob"]).astype(float)
            params = ajustar_platt(Pv, Yv)
            T = ajustar_temperatura(Pv, Yv)
            Pc = aplicar_platt(Pt, params)
            soma = soma + Pc
            por_semente.append({
                "original": stats.kaggle_weighted_logloss(Yt, Pt),
                "platt": stats.kaggle_weighted_logloss(Yt, Pc),
                "temperatura": stats.kaggle_weighted_logloss(Yt, aplicar_temperatura(Pt, T)),
                "T": T,
                "platt_a_min": min(p[0] for p, col in zip(params, Pv.T) if np.ptp(col) > 0) if np.ptp(Pv[:, 0]) > 0 else 0.0,
                "media_prevista_epidural": float(Pt[:, 1].mean()),
                "media_prevista_any": float(Pt[:, 0].mean())})
        calibradas[config] = soma / len(sementes)
        linha = {"config": config, "n_sementes": len(sementes)}
        for chave in por_semente[0]:
            linha[chave], linha[chave + "_dp"] = stats.mean_std_over_seeds([m[chave] for m in por_semente])
        linhas.append(linha)
        print("%-52s original %.4f | platt %.4f | temperatura %.4f" % (
            config, linha["original"], linha["platt"], linha["temperatura"]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(linhas).sort_values("platt").to_csv(os.path.join(a.out, "calibracao.csv"), index=False, float_format="%.5f")

    pares, pat = [], te["PatientID"].values
    for config in sorted(c for c in calibradas if "_linear_" in c):
        d, lo, hi, p = stats.paired_bootstrap(Yt, calibradas[config], calibradas["baseline_hog_rf"], pat,
                                              metric=stats.kaggle_weighted_logloss, n_boot=a.n_boot)
        pares.append({"A": config, "B": "baseline_hog_rf", "dif_logloss": d, "ic_lo": lo, "ic_hi": hi,
                      "p_bootstrap_pareado": p})
        print("calibrado %s - HOG: %.4f [%.4f; %.4f]" % (config, d, lo, hi), flush=True)
    pd.DataFrame(pares).to_csv(os.path.join(a.out, "calibracao_pareada.csv"), index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
