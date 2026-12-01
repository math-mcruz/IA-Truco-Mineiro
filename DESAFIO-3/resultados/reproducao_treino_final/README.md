# Reprodução do treino oficial do PPO (seed 42) com diagnóstico

Gerado em 30/11/2026 rodando o código do zip revisado, sem nenhuma alteração:

    python src/treinar.py --episodios 5000 --seed 42 --saida <pasta>

Ambiente: Gymnasium 1.4.0 (oficial), PyTorch 2.15 em CPU, 1 thread.

Comparado com `DESAFIO-3/resultados/treino_final/`:
- `treino.csv` e `avaliacao.csv`: idênticos, byte a byte.
- `modelo.pt`: pesos idênticos.
- Avaliação final: 76,3% (1.526 de 2.000), 146.900 decisões e 22.960 atualizações, iguais.

Por isso o `diagnostico.csv` desta pasta é o diagnóstico do treino oficial de 76,3%.
O `config.json` e o `final.json` daqui diferem do oficial só nas versões e nos tempos
(medidos nesta máquina; não comparar com o DQN).

A execução de `validacao_instrumentada/` (77,05%) não sai do código entregue: o mesmo código,
com Gymnasium oficial, reproduz o treino de 76,3% de novo. A diferença veio do ambiente em que
aquela execução foi feita (camada mínima no lugar do Gymnasium), não do código.
