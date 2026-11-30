import numpy as np, pandas as pd
from src.common import SUBTYPES
from src.submissao import gerar_csvs, montar_csv, particao


def test_montar_csv_respeita_ids_e_preenche_ausentes():
    sample = pd.DataFrame({"ID": [f"ID_{i}_{c}" for i in ("a", "b", "c") for c in reversed(SUBTYPES)], "Label": 0.5})
    prob = np.arange(12).reshape(2, 6) / 100  # imagens ID_b e ID_a, nesta ordem
    prior = np.arange(6) / 10
    t, faltando = montar_csv(sample, np.array(["ID_b", "ID_a"]), prob, prior)
    v = dict(zip(t.ID, t.Label))
    assert faltando == 1 and list(t.ID) == list(sample.ID)
    for j, c in enumerate(SUBTYPES):
        assert v[f"ID_b_{c}"] == prob[0, j] and v[f"ID_a_{c}"] == prob[1, j] and v[f"ID_c_{c}"] == prior[j]


def test_gerar_csvs_semente0_e_media(tmp_path):
    sample = tmp_path / "sample.csv"
    pd.DataFrame({"ID": [f"ID_a_{c}" for c in SUBTYPES], "Label": 0.5}).to_csv(sample, index=False)
    for s, valor in enumerate((0.1, 0.2, 0.6)):
        d = tmp_path / "runs" / f"m_finetune_s{s}"; d.mkdir(parents=True)
        np.savez(d / "preds.npz", test_ids=np.array(["ID_a"]), test_prob=np.full((1, 6), valor))
    gerar_csvs(str(tmp_path / "runs"), str(sample), np.zeros(6), str(tmp_path / "csv"))
    assert np.allclose(pd.read_csv(tmp_path / "csv" / "m_finetune_s0.csv").Label, 0.1)
    assert np.allclose(pd.read_csv(tmp_path / "csv" / "m_finetune_media3.csv").Label, 0.3)


def test_particao_do_teste_oficial(tmp_path):
    pd.DataFrame({"image_id": ["ID_b", "ID_a"], "bin": "x.bin", "offset": 0, "length": 1}).to_csv(tmp_path / "index_shard0.csv", index=False)
    df = particao(str(tmp_path))
    assert list(df.image_id) == ["ID_a", "ID_b"] and (df.split == "test").all()
