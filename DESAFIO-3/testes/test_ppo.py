import numpy as np
import torch
from ppo import AgentePPO, calcular_gae
from rede_neural import RedeNeural


def test_formato_rede():
    logits, valor = RedeNeural()(torch.zeros(3, 127))
    assert logits.shape == (3, 9) and valor.shape == (3,)


def test_mascara():
    agente = AgentePPO(4, 5)
    estado = np.ones(4, np.float32)
    mascara = np.array([False, True, False, True, False])
    p, _ = agente.probabilidades(estado, mascara)
    assert np.all(p[~mascara] == 0) and np.isclose(p.sum(), 1)
    assert {agente.escolher(estado, mascara) for _ in range(80)} <= {1, 3}
    assert agente.escolher(estado, mascara, False) == p.argmax()


def test_gae_terminais_e_bootstrap():
    adv, ret = calcular_gae([1, 2, 3], [0, 0, 0], [True, False, False], 4, 1, 1)
    np.testing.assert_allclose(adv, [1, 9, 7])
    np.testing.assert_allclose(ret, adv)


def test_aprender_modifica_pesos_e_limpa_memoria():
    agente = AgentePPO(4, 3)
    agente.epocas, agente.lote = 2, 8
    estado = np.ones(4, np.float32)
    mascara = np.array([True, False, True])
    antes = [p.detach().clone() for p in agente.rede.parameters()]
    for i in range(25):
        a, lp, v = agente.decidir(estado, mascara)
        agente.guardar(estado, mascara, a, float(a == 0), i % 5 == 4, lp, v)
    perda = agente.aprender(estado, True)
    assert np.isfinite(perda) and not agente.memoria
    assert all(torch.isfinite(p).all() for p in agente.rede.parameters())
    assert any(not torch.equal(p, old) for p, old in zip(agente.rede.parameters(), antes))


def test_salvar_carregar(tmp_path):
    agente = AgentePPO(4, 3)
    estado, mascara = np.ones(4, np.float32), np.array([True, False, True])
    caminho = tmp_path / 'modelo.pt'
    agente.salvar(caminho)
    outro = AgentePPO(4, 3, seed=99)
    outro.carregar(caminho)
    p, v = agente.probabilidades(estado, mascara)
    p2, v2 = outro.probabilidades(estado, mascara)
    np.testing.assert_allclose(p, p2)
    assert v == v2


def test_diagnostico_por_minibatch():
    agente = AgentePPO(4, 3)
    agente.epocas, agente.lote = 2, 8
    estado = np.ones(4, np.float32)
    mascara = np.array([True, False, True])
    for _ in range(9):
        a, lp, v = agente.decidir(estado, mascara)
        agente.guardar(estado, mascara, a, 0.0, False, lp, v)
    agente.aprender(estado, False)
    linhas = np.asarray(agente.diagnostico)
    assert len(linhas) == agente.updates == 4
    assert np.isfinite(linhas).all()
    assert np.all(linhas[:, 4] >= 0)
    assert np.all(linhas[:, 5] >= -1e-7)
    assert np.all((linhas[:, 6] >= 0) & (linhas[:, 6] <= 1))
