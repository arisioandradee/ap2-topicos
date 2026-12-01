import numpy as np, pandas as pd

from src.common import SUBTYPES
from src.metricas_validacao import metades_por_paciente, metricas_cruzadas, resumir


def test_metades_nao_dividem_paciente():
    pacientes = np.repeat(["p%d" % i for i in range(11)], 3)
    m = metades_por_paciente(pacientes)
    por_paciente = pd.Series(m).groupby(pacientes).nunique()
    assert (por_paciente == 1).all()
    assert pd.Series(m).groupby(pacientes).first().sum() == 5
    assert (m == metades_por_paciente(pacientes)).all()


def test_limiar_vem_da_outra_metade():
    # na metade A os escores sao separaveis em torno de 0,2 e na B em torno de 0,8:
    # o limiar de uma metade classifica mal a outra, e isso precisa aparecer
    metade = np.array([True] * 4 + [False] * 4)
    y = np.array([0, 0, 1, 1] * 2)
    p = np.array([0.1, 0.15, 0.25, 0.3, 0.7, 0.75, 0.85, 0.9])
    m = metricas_cruzadas(y, p, metade)
    assert m["bal_acc"] == 0.5


def test_resumo_media_das_sementes():
    rng = np.random.default_rng(0)
    va = pd.DataFrame({c: rng.integers(0, 2, 40) for c in SUBTYPES})
    va["PatientID"] = np.repeat(np.arange(10), 4)
    probs = [rng.random((40, 6)) for _ in range(3)]
    metade = metades_por_paciente(va["PatientID"].values)
    linha = resumir(va, metade, probs, "x", n_boot=20)
    assert linha["n_sementes"] == 3
    assert linha["val_auc_roc_dp"] > 0
    assert linha["val_auc_ic_lo"] <= linha["val_auc_ic_hi"]
