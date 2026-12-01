"""2 de 3: coleta on-policy, GAE e objetivo PPO com clipping."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from rede_neural import RedeNeural


def calcular_gae(recompensas, valores, finais, valor_final, gamma=0.99, lam=0.95):
    """Não propaga vantagem entre partidas; usa bootstrap se rollout termina no meio."""
    vantagens = np.zeros(len(recompensas), dtype=np.float32)
    vantagem = 0.0
    for i in reversed(range(len(recompensas))):
        continua = 1.0 - float(finais[i])
        proximo = valor_final if i == len(recompensas)-1 else valores[i+1]
        delta = recompensas[i] + gamma * proximo * continua - valores[i]
        vantagem = delta + gamma * lam * continua * vantagem
        vantagens[i] = vantagem
    return vantagens, vantagens + np.asarray(valores, dtype=np.float32)


class AgentePPO:
    def __init__(self, entradas=127, acoes=9, seed=42):
        self.entradas, self.acoes = entradas, acoes
        self.gamma, self.lam = 0.99, 0.95
        self.rollout, self.lote, self.epocas = 1024, 64, 10
        self.clip, self.entropia, self.coef_critic = 0.2, 0.01, 0.5
        self.lr, self.grad_clip = 0.0003, 0.5
        self.sorteador = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.rede = RedeNeural(entradas, acoes)
        self.otimizador = torch.optim.Adam(self.rede.parameters(), lr=self.lr)
        self.memoria = []
        self.updates = 0
        self.ciclos = 0
        self.diagnostico = []

    @staticmethod
    def distribuicao(logits, mascara):
        # Categorical normaliza os logits; ações inválidas recebem probabilidade zero.
        return Categorical(logits=logits.masked_fill(~mascara, -torch.inf))

    @torch.no_grad()
    def decidir(self, estado, mascara, explorar=True):
        x = torch.as_tensor(estado, dtype=torch.float32)
        mask = torch.as_tensor(mascara, dtype=torch.bool)
        if not mask.any():
            raise ValueError('Nenhuma ação válida')
        logits, valor = self.rede(x)
        dist = self.distribuicao(logits, mask)
        acao = dist.sample() if explorar else dist.logits.argmax()
        return int(acao), float(dist.log_prob(acao)), float(valor)

    def escolher(self, estado, mascara, explorar=True):
        return self.decidir(estado, mascara, explorar)[0]

    @torch.no_grad()
    def probabilidades(self, estado, mascara):
        logits, valor = self.rede(torch.as_tensor(estado, dtype=torch.float32))
        dist = self.distribuicao(logits, torch.as_tensor(mascara, dtype=torch.bool))
        return dist.probs.numpy(), float(valor)

    def guardar(self, estado, mascara, acao, recompensa, terminou, log_prob, valor):
        self.memoria.append((np.array(estado, copy=True), np.array(mascara, copy=True),
                             int(acao), float(recompensa), bool(terminou),
                             float(log_prob), float(valor)))

    def aprender(self, proximo, terminou):
        """Atualiza usando apenas o rollout atual e depois esvazia a memória."""
        if not self.memoria:
            return None
        estados, mascaras, acoes, recompensas, finais, log_probs, valores = zip(*self.memoria)
        with torch.no_grad():
            valor_final = 0.0 if terminou else float(self.rede(torch.as_tensor(
                proximo, dtype=torch.float32))[1])
        vantagens, retornos = calcular_gae(recompensas, valores, finais, valor_final,
                                           self.gamma, self.lam)
        s = torch.tensor(np.stack(estados), dtype=torch.float32)
        m = torch.tensor(np.stack(mascaras), dtype=torch.bool)
        a = torch.tensor(acoes, dtype=torch.long)
        antigo = torch.tensor(log_probs, dtype=torch.float32)
        adv = torch.tensor(vantagens)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        alvo = torch.tensor(retornos)
        perdas = []
        for epoca in range(1, self.epocas + 1):
            ordem = self.sorteador.permutation(len(a))
            for inicio in range(0, len(a), self.lote):
                i = ordem[inicio:inicio+self.lote]
                logits, v = self.rede(s[i])
                dist = self.distribuicao(logits, m[i])
                log_razao = dist.log_prob(a[i]) - antigo[i]
                razao = log_razao.exp()
                objetivo = torch.minimum(razao * adv[i],
                    razao.clamp(1-self.clip, 1+self.clip) * adv[i])
                perda_actor = -objetivo.mean()
                perda_critic = (v - alvo[i]).square().mean()
                perda = perda_actor + self.coef_critic * perda_critic - self.entropia * dist.entropy().mean()
                self.otimizador.zero_grad()
                perda.backward()
                nn.utils.clip_grad_norm_(self.rede.parameters(), self.grad_clip)
                self.otimizador.step()
                self.updates += 1
                # Valores do minibatch antes da atualização, sem alterar a otimização.
                with torch.no_grad():
                    kl = ((razao - 1) - log_razao).mean()
                    fracao = ((razao - 1).abs() > self.clip).float().mean()
                    self.diagnostico.append((self.updates, self.ciclos + 1, epoca,
                        len(i), float(dist.entropy().mean()), float(kl),
                        float(fracao), float(perda.detach()), float(perda_actor.detach()),
                        float(perda_critic.detach())))
                perdas.append(float(perda.detach()))
        self.memoria.clear()
        self.ciclos += 1
        return float(np.mean(perdas))

    def salvar(self, caminho):
        torch.save({'rede': self.rede.state_dict(), 'obs_dim': self.entradas,
                    'n_actions': self.acoes, 'algorithm': 'ppo'}, caminho)

    def carregar(self, caminho):
        dados = torch.load(caminho, map_location='cpu', weights_only=True)
        self.rede.load_state_dict(dados['rede'])
