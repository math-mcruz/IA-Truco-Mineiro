# Agente de Truco Mineiro com Aprendizado por Reforço

Alunos: Matheus Cruz e Tarik

Um agente que joga Truco Mineiro 2 contra 2, com baralho vazio. O agente controla um jogador; o parceiro e os adversários são bots com regras fixas.

## Desafio 1 — Definição do problema

Apresentação: [DESAFIO-1/Agente-Truco.pdf](DESAFIO-1/Agente-Truco.pdf)

- **Estado:** cartas na mão, cartas jogadas, resultados das rodadas, maior carta na mesa, valor da mão e placar.
- **Ações:** nove estratégias: matar barato, matar forte, deixar fazer, esconder, abrir forte, abrir fraco, trucar, aceitar e correr.
- **Recompensa:** tentos ganhos menos tentos perdidos pela dupla ao fim de cada mão.

## Desafio 2 — DQN

Código e detalhes: [DESAFIO-2/README.md](DESAFIO-2/README.md)

Foi treinada do zero uma rede DQN com máscara de ações, usando **5.000 partidas** (seed 42). Na avaliação final, sem exploração, o agente venceu **79,4% de 2.000 partidas** contra os bots do ambiente.

![Evolução da recompensa no treinamento](DESAFIO-2/resultados/treino_final/grafico_recompensa.png)

[Ver gráfico da taxa de vitórias](DESAFIO-2/resultados/treino_final/grafico_vitorias.png)

## Desafio 3 — PPO

Código e detalhes: [DESAFIO-3/README.md](DESAFIO-3/README.md)

Foi implementado um agente PPO discreto em PyTorch, com arquitetura Actor-Critic, máscara de ações, Rollout Buffer, GAE e clipping. O ambiente, os bots, as 127 características do estado, as nove ações e as recompensas do Desafio 2 foram preservados.

O PPO foi treinado do zero durante **5.000 partidas** (seed 42). Na avaliação final determinística, venceu **76,3% de 2.000 partidas** contra os mesmos bots.

## Comparação — DQN × PPO

| Métrica | DQN | PPO |
| --- | ---: | ---: |
| Partidas de treinamento | 5.000 | 5.000 |
| Seed | 42 | 42 |
| Taxa de vitória inicial | 13,5% | 13,5% |
| Taxa de vitória após 500 partidas | 34,5% | 57,5% |
| Taxa de vitória após 5.000 partidas | 75,0% | 71,5% |
| Partidas na avaliação final | 2.000 | 2.000 |
| **Taxa de vitória final** | **79,4%** | **76,3%** |

O PPO apresentou maior taxa de vitória na avaliação após 500 partidas, enquanto o DQN terminou à frente por 3,1 pontos percentuais na avaliação final. A comparação utiliza as mesmas sementes de avaliação e políticas determinísticas. Os resultados correspondem a uma única seed de treinamento e não demonstram superioridade geral de um algoritmo.

- [Dados comparativos](DESAFIO-3/resultados/comparacao/avaliacao_comparativa.csv)
- [Resultados finais](DESAFIO-3/resultados/comparacao/tabela_final.csv)
- [Reprodução e diagnósticos do PPO](DESAFIO-3/resultados/reproducao_treino_final/)
- [Apresentação conjunta — Desafios 2 e 3 (PDF)](DESAFIO-3/slide/PPO-DQN-Agente-Truco.pdf)

## Como rodar

Na raiz do repositório, execute os comandos do desafio desejado.

### Desafio 2 — DQN

```bash
python -m pip install -r DESAFIO-2/requirements.txt
python -m pytest -q DESAFIO-2/testes
python DESAFIO-2/src/ver_jogo.py
python DESAFIO-2/src/treinar.py --rapido --saida DESAFIO-2/resultados/teste_rapido
```

### Desafio 3 — PPO

```bash
python -m pip install -r DESAFIO-3/requirements.txt
python -m pytest -q DESAFIO-3/testes
python DESAFIO-3/src/ver_jogo.py
python DESAFIO-3/src/treinar.py --rapido --saida DESAFIO-3/resultados/teste_rapido
```

Para reproduzir o treinamento completo do PPO sem sobrescrever os resultados incluídos:

```bash
python DESAFIO-3/src/treinar.py --episodios 5000 --seed 42 --saida DESAFIO-3/resultados/minha_tentativa
```

Para exportar os dados comparativos dos resultados originais:

```bash
python DESAFIO-3/src/comparar.py
```

Os testes de treinamento rápido utilizam um protocolo reduzido e não devem ser usados na comparação final.
