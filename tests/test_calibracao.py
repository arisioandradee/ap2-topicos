import numpy as np
from sklearn.linear_model import LogisticRegression

from src import stats
from src.calibracao import (ajustar_platt, ajustar_platt_coluna, aplicar_platt, ajustar_temperatura,
                            aplicar_temperatura, logito, sigmoide)


def test_platt_coluna_confere_com_regressao_logistica():
    rng = np.random.default_rng(0)
    z = rng.normal(-2, 1.5, 4000)
    y = (rng.random(4000) < sigmoide(1.7 * z - 1.0)).astype(float)
    a, b = ajustar_platt_coluna(z, y)
    ref = LogisticRegression(C=1e12, tol=1e-10, max_iter=1000).fit(z[:, None], y)
    assert abs(a - ref.coef_[0, 0]) < 1e-3 and abs(b - ref.intercept_[0]) < 1e-3


def test_saida_constante_vai_para_a_prevalencia():
    y = np.r_[np.ones(10), np.zeros(90)]
    a, b = ajustar_platt_coluna(np.full(100, logito(0.5)), y)
    assert a == 0.0 and abs(sigmoide(b) - 0.1) < 1e-9


def test_platt_corrige_nivel_sem_mudar_a_ordem():
    rng = np.random.default_rng(1)
    z = rng.normal(-5, 2, (3000, 6))
    Y = (rng.random((3000, 6)) < sigmoide(z)).astype(float)
    inflada = sigmoide(z + 3)  # probabilidades altas demais
    Pc = aplicar_platt(inflada, ajustar_platt(inflada, Y))
    assert stats.kaggle_weighted_logloss(Y, Pc) < stats.kaggle_weighted_logloss(Y, inflada)
    assert (np.argsort(Pc[:, 0], kind="stable") == np.argsort(inflada[:, 0], kind="stable")).all()


def test_temperatura_recupera_escala():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 2, (20000, 6))
    Y = (rng.random((20000, 6)) < sigmoide(z)).astype(float)
    T = ajustar_temperatura(sigmoide(z * 2), Y)
    assert abs(T - 2) < 0.15
    w = np.clip(z, -7, 7)  # fora disso a probabilidade e limitada antes do logaritmo
    assert np.allclose(aplicar_temperatura(sigmoide(w * 2), 2.0), sigmoide(w), atol=1e-5)
