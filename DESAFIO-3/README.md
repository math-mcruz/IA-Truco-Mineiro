# PPO no Truco Mineiro — Desafio 3

Implementação didática de Proximal Policy Optimization (PPO) discreto em PyTorch. O agente controla o assento 0 e joga com e contra três bots de regras fixas. O ambiente, as regras, os bots, as observações de 127 características, as nove ações e as recompensas do Desafio 2 foram copiados sem alterações. O DQN anterior continua independente e preservado.

## Estrutura

- `src/rede_neural.py`: rede Actor-Critic, duas camadas compartilhadas de 128 neurônios com ReLU, 9 logits e 1 valor.
- `src/ppo.py`: seleção de ações com máscara, memória on-policy, GAE, objetivo recortado e atualização dos pesos.
- `src/treinar.py`: treinamento por partidas, avaliações determinísticas, CSVs e modelo.
- `src/comparar.py`: exportação dos dados comparativos reais em CSV e JSON, sem novo treinamento.
- `src/ver_jogo.py`: demonstração das probabilidades e do valor do estado.
- `testes/`: testes automatizados de software.
- `estudo/`: aula de revisão sem questionários.

## Instalar e reproduzir

No terminal, a partir da raiz `IA-Truco-Mineiro`:

```bash
cd DESAFIO-3
python -m pip install -r requirements.txt
python -m pytest -q testes
python src/treinar.py --episodios 5000 --seed 42 --saida resultados/minha_tentativa
```

A opção `--saida` evita sobrescrever os resultados incluídos. Para um teste rápido, use `python src/treinar.py --rapido --saida resultados/teste_rapido`. Essa execução reduz o protocolo de avaliação e não deve ser usada na comparação final.

Para demonstrar o modelo incluído: `python src/ver_jogo.py`. Para exportar os dados para os gráficos comparativos: `python src/comparar.py`. Para comparar sua própria execução: `python src/comparar.py --ppo resultados/minha_tentativa --saida resultados/minha_comparacao`.

## Configuração do PPO

| Parâmetro | Valor |
|---|---:|
| Partidas de treinamento | 5.000 |
| Seed | 42 |
| Learning rate (Adam) | 0,0003 |
| Gamma | 0,99 |
| Lambda GAE | 0,95 |
| Rollout | 1.024 decisões |
| Minibatch | 64 |
| Épocas por rollout | 10 |
| Clip | 0,2 |
| Coeficiente de entropia | 0,01 |
| Coeficiente da perda do crítico | 0,5 |
| Limite da norma do gradiente | 0,5 |
| Recompensa de treinamento | tentos / 12 |

O PPO coleta experiências com a política atual, calcula vantagens GAE e retornos estimados, atualiza a rede durante dez épocas e descarta o rollout. Um rollout pode atravessar o fim de uma partida; os indicadores terminais impedem que a vantagem de uma partida se propague para outra. No fim do treinamento, o último rollout parcial também é aproveitado. Em avaliação, escolhe a maior probabilidade válida sem atualizar os pesos. Não usa epsilon, Replay Buffer persistente ou Target Network.

## Protocolo comparativo

O treinamento usa as sementes `42 * 10_000_000 + episodio`. Avaliação de 200 partidas (sementes 1.000.000 a 1.000.199) no episódio 1 e a cada 500 episódios. Avaliação final de 2.000 partidas novas (sementes 2.000.000 a 2.001.999). A recompensa registrada nos CSVs é em tentos originais. O PPO também registra o total acumulado de decisões e atualizações. O número de partidas é o orçamento principal: não significa que os agentes tenham o mesmo número de decisões ou atualizações. Uma única seed e bots fixos limitam a generalização.

## Proveniência da execução incluída

O ambiente de execução usado para produzir os resultados não dispunha do pacote Gymnasium e a instalação/download falhou. Foi usada exclusivamente durante essa execução uma camada local mínima que reproduz a interface `Env.reset(seed=...)` com NumPy PCG64/SeedSequence e os metadados `Box`/`Discrete` utilizados pelo jogo. Essa camada não faz parte do código entregue. A lógica do ambiente de Truco não foi modificada. Os 32 testes passaram na execução original; os cinco testes do PPO também passaram independentemente dessa camada. O modelo DQN original foi reavaliado com as mesmas 2.000 sementes e reproduziu exatamente 79,4% de vitórias. Uma revisão externa relatada pelos autores reproduziu os 76,3% com Gymnasium instalado; essa confirmação não foi executada independentemente neste ambiente. Os JSONs originais foram preservados como registros históricos, inclusive os metadados inseridos manualmente na época. A nova versão de `treinar.py` passa a gerar automaticamente esses metadados. Os resultados registrados são de partidas efetivamente executadas, não estimativas.

## Referências conceituais

- Schulman et al., Proximal Policy Optimization Algorithms (2017): https://arxiv.org/abs/1707.06347
- Schulman et al., High-Dimensional Continuous Control Using Generalized Advantage Estimation (2015): https://arxiv.org/abs/1506.02438
- Materiais da disciplina: https://github.com/albertiniufu/gbc063 e https://github.com/albertiniufu/rl-arena

A implementação é própria, seguindo o estilo do Desafio 2. A taxa de aprendizado 3e-4, as dez épocas, minibatch 64, clip 0,2 e limite do gradiente 0,5 coincidem com os padrões documentados do [MaskablePPO (SB3-Contrib 2.5.0)](https://sb3-contrib.readthedocs.io/en/v2.5.0/modules/ppo_mask.html). O rollout 1.024 e a entropia 0,01 são escolhas do projeto; não são os padrões dessa biblioteca. O [notebook 4_ppo do professor](https://github.com/albertiniufu/gbc063/blob/main/atividades/4_ppo.ipynb) é uma referência conceitual, não uma configuração que reproduzimos integralmente. Mantemos os parâmetros originais para evitar ajustes após observar os resultados. Não há busca de hiperparâmetros.

## Diagnósticos e tempo

`diagnostico.csv` é gerado por minibatch (um passo do otimizador), com ciclo de rollout, época, amostras, entropia, KL aproximada e fração fora da faixa de clipping. A KL é estimada por `mean(exp(log_razao) - 1 - log_razao)`, e a fração recortada por `mean(abs(razao - 1) > clip)`. São medidas antes da atualização correspondente, não limites rígidos nem prova de estabilidade. A entropia depende da quantidade de ações válidas. Também são registradas as perdas. O `config.json` registra versões reais do ambiente e tempos separados: treino (coleta e otimização, excluindo avaliações periódicas), avaliações periódicas e avaliação final; não inclui geração de gráficos. Não há tempo original comparável do DQN nos arquivos.

## Apresentação conjunta

O DQN original (seed 42) permanece intacto. O comparativo utiliza uma única execução de cada algoritmo, sem média ou desvio-padrão entre seeds. O gráfico principal será a taxa de vitória nas avaliações determinísticas; a recompensa durante treinamento é apenas descritiva, pois as explorações são diferentes. Os CSVs em `resultados/comparacao/` servem de entrada para os gráficos finais, que serão preparados separadamente com o padrão visual dos slides anteriores. Consulte `apresentacao/ROTEIRO.md`.

## Resultados da execução incluída

| Métrica | DQN | PPO |
|---|---:|---:|
| Recompensa média — primeiras 200 | -6,730 | -5,685 |
| Recompensa média — últimas 200 | +4,070 | +4,285 |
| Vitórias — primeira avaliação | 13,5% | 13,5% |
| Vitórias — avaliação no episódio 5.000 | 75,0% | 71,5% |
| Vitórias — avaliação final independente | 79,4% | 76,3% |

PPO: 146.900 decisões de treinamento. Os resultados do PPO foram obtidos sob a limitação de execução indicada acima; a comparação usa o DQN original, sem retreinamento. Os dados não demonstram superioridade geral de um algoritmo.

## Validação instrumentada (execução auxiliar)

A versão revisada passou em 33 testes automatizados usando a camada de compatibilidade local. Foi executado um novo treinamento de 5.000 partidas, seed 42 e mesmos hiperparâmetros, com os novos registros; obteve 77,05% na avaliação final (1.541 de 2.000). A trajetória divergiu da execução histórica e a causa não foi isolada. Os resultados e diagnósticos desta execução estão separados em `resultados/validacao_instrumentada/`; não pertencem ao modelo histórico de 76,3%. Não usar os diagnósticos novos como prova de estabilidade da execução histórica. O Gymnasium real continuou indisponível neste ambiente. Para validar com o pacote real, execute o comando de reprodução acima; se desejar, gere a comparação da nova execução via `python src/comparar.py --ppo resultados/minha_tentativa --saida resultados/minha_comparacao`. A comparação principal e o roteiro continuam utilizando o PPO original de 76,3% e o DQN original de 79,4%. Não foram testadas outras seeds ou configurações.

## Reprodução externa com Gymnasium oficial (30/11/2026)

Os arquivos fornecidos em `reproducao_treino_final.zip` foram extraídos para `resultados/reproducao_treino_final/`, sem substituir nenhum resultado histórico. O `final.json` registra 76,3% de vitórias, 146.900 decisões e 22.960 atualizações; o `diagnostico.csv` possui 22.960 linhas de dados. As médias ponderadas dos diagnósticos foram conferidas a partir do CSV. O `LEIAME.md` da reprodução informa que os pesos e os CSVs de treino e avaliação foram idênticos aos do treino oficial, com Gymnasium 1.4.0 e PyTorch 2.15.0+cu132 em CPU. Esses pesos e CSVs não estão incluídos no ZIP de reprodução, portanto a equivalência foi relatada, não verificada independentemente aqui. A execução auxiliar de 77,05% permanece separada. Não comparar tempos de máquinas distintas.

Os contadores de 125.223 decisões e 31.056 atualizações do DQN foram informados como provenientes de um retreino de 18/11, e não constam dos arquivos originais. Permanecem nulos nos dados comparativos originais e devem ser acompanhados dessa ressalva se apresentados.
