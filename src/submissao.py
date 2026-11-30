"""Predicoes do teste oficial (stage_2_test) para a submissao tardia no Kaggle.

  python -m src.submissao particao --img_dir <teste_convertido> --out teste.csv
  python -m src.submissao hog_rf   --img_dir <treino_convertido> --splits <splits.csv> \
      --test_dir <teste_convertido> --pesos <pasta_com_as_execucoes> --out <runs_teste>
  python -m src.submissao csv      --runs <runs_teste> --sample <stage_2_sample_submission.csv> \
      --splits <splits.csv> --out <pasta_dos_csv>

O arquivo de cada configuracao usa a semente 0. A media das probabilidades das tres sementes e gerada a
parte (sufixo _media3), para ser avaliada como fator separado. Imagens que nao puderam ser convertidas
recebem a prevalencia do treino.
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd
from .common import SUBTYPES


def particao(img_dir):
    """Tabela com todas as imagens convertidas do teste oficial, na particao 'test'."""
    idx = sorted(glob.glob(os.path.join(img_dir, "**", "index_shard*.csv"), recursive=True))
    assert idx, "nenhum index_shard*.csv em " + img_dir
    ids = pd.concat([pd.read_csv(p, usecols=["image_id"]) for p in idx]).image_id.sort_values().values
    df = pd.DataFrame({"image_id": ids, "split": "test"})
    for c in SUBTYPES:
        df[c] = 0  # sem rotulos publicos
    assert df.image_id.is_unique
    return df


def montar_csv(sample, ids, prob, prior):
    """Preenche o arquivo de exemplo (ID = <imagem>_<subtipo>, Label) com as probabilidades."""
    partes = sample.ID.str.rsplit("_", n=1, expand=True)
    linha = pd.Index(ids).get_indexer(partes[0])
    coluna = pd.Index(SUBTYPES).get_indexer(partes[1])
    assert (coluna >= 0).all(), "subtipo desconhecido no arquivo de exemplo"
    valor = np.asarray(prior, float)[coluna]
    achou = linha >= 0
    valor[achou] = np.asarray(prob, float)[linha[achou], coluna[achou]]
    assert np.isfinite(valor).all()
    return pd.DataFrame({"ID": sample.ID, "Label": valor}), int((~achou).sum() // len(SUBTYPES))


def gerar_csvs(runs, sample_csv, prior, out):
    sample = pd.read_csv(sample_csv).drop_duplicates("ID")
    grupos = {}
    for d in sorted(glob.glob(os.path.join(runs, "*"))):
        m = re.fullmatch(r"(.+)_s(\d+)", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "preds.npz")):
            grupos.setdefault(m.group(1), {})[int(m.group(2))] = os.path.join(d, "preds.npz")
    os.makedirs(out, exist_ok=True)
    for config, sementes in grupos.items():
        ids, probs = None, []
        for s in sorted(sementes):
            z = np.load(sementes[s], allow_pickle=True)
            if ids is None:
                ids = z["test_ids"]
            assert (z["test_ids"] == ids).all(), "ordem das imagens difere entre sementes"
            probs.append(z["test_prob"].astype(float))
        saidas = {config + "_s%d" % min(sementes): probs[0]}
        if len(probs) == 3:
            saidas[config + "_media3"] = np.mean(probs, axis=0)
        for nome, p in saidas.items():
            tabela, faltando = montar_csv(sample, ids, p, prior)
            tabela.to_csv(os.path.join(out, nome + ".csv"), index=False)
            print(nome, "linhas:", len(tabela), "imagens sem predicao:", faltando, flush=True)


def hog_rf(img_dir, splits, test_dir, pesos, out, n_jobs=-1):
    """Retreina o HOG + Random Forest (semente 0, configuracao ja escolhida na validacao) e prediz o teste oficial.

    O modelo do TP1 nao foi salvo. A AUC de validacao do retreino e comparada com a registrada no treino original.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from .baselines import features
    from .common import seed_everything
    info = json.load(open(os.path.join(pesos, "baseline_hog_rf_s0", "run.json")))
    n, md, ms = info["args"]["cfg(n_est,max_depth,min_split)"]
    df = pd.read_csv(splits)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    te = particao(test_dir)
    Xtr, Xva, Xte = features(tr, img_dir, n_jobs), features(va, img_dir, n_jobs), features(te, test_dir, n_jobs)
    seed_everything(0)
    rf = RandomForestClassifier(n_estimators=n, max_depth=md, min_samples_split=ms, random_state=0, n_jobs=n_jobs)
    rf.fit(Xtr, tr["any"].values)
    auc = roc_auc_score(va["any"].values, rf.predict_proba(Xva)[:, 1])
    print("AUC de validacao: retreino %.6f | original %.6f" % (auc, info["val_auc_any_full"]), flush=True)
    prior = tr[SUBTYPES].mean().values
    prob = np.tile(prior, (len(te), 1)).astype(np.float32)
    prob[:, 0] = rf.predict_proba(Xte)[:, 1]
    destino = os.path.join(out, "baseline_hog_rf_s0")
    os.makedirs(destino, exist_ok=True)
    np.savez_compressed(os.path.join(destino, "preds.npz"), test_ids=te.image_id.values, test_prob=prob)


def trivial(splits, ids):
    prior = pd.read_csv(splits).query("split == 'train'")[SUBTYPES].mean().values
    return np.tile(prior, (len(ids), 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("particao"); p.add_argument("--img_dir", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("hog_rf")
    for nome in ("--img_dir", "--splits", "--test_dir", "--pesos", "--out"):
        p.add_argument(nome, required=True)
    p = sub.add_parser("csv")
    for nome in ("--runs", "--sample", "--splits", "--out"):
        p.add_argument(nome, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "particao":
        df = particao(a.img_dir)
        df.to_csv(a.out, index=False)
        print("imagens do teste oficial:", len(df))
    elif a.cmd == "hog_rf":
        hog_rf(a.img_dir, a.splits, a.test_dir, a.pesos, a.out)
    else:
        prior = pd.read_csv(a.splits).query("split == 'train'")[SUBTYPES].mean().values
        gerar_csvs(a.runs, a.sample, prior, a.out)
        sample = pd.read_csv(a.sample).drop_duplicates("ID")
        tabela, _ = montar_csv(sample, [], np.zeros((0, len(SUBTYPES))), prior)  # trivial: so a prevalencia
        tabela.to_csv(os.path.join(a.out, "baseline_trivial.csv"), index=False)


if __name__ == "__main__":
    main()
