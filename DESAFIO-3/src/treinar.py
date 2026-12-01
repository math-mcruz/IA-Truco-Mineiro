"""3 de 3: coleta rollouts do PPO, treina e avalia.

Demo rápida:     python src/treinar.py --rapido
Treino escolhido: python src/treinar.py --episodios 5000 --seed 42

A execução cria 2 gráficos: evolução da recompensa e taxa de vitórias.
"""
import argparse
import csv
import json
import platform
from time import perf_counter
import gymnasium
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ppo import AgentePPO
from truco.ambiente import TrucoEnv

RAIZ = Path(__file__).resolve().parent.parent


def avaliar(agente, env, partidas=100, primeira_seed=1_000_000):
    """Sem exploração e sem atualizar pesos: mede a política atual."""
    vitorias = 0
    for seed in range(primeira_seed, primeira_seed + partidas):
        estado, info = env.reset(seed=seed)
        terminou = False
        while not terminou:
            acao = agente.escolher(estado, info['mascara'], explorar=False)
            estado, _, terminou, _, info = env.step(acao)
        vitorias += bool(info['venceu'])
    return vitorias / partidas


def desenhar_graficos(registros, avaliacoes, pasta):
    """Desenha a recompensa média e a avaliação da própria execução."""
    episodios = [linha[0] for linha in registros]
    recompensas = np.array([linha[1] for linha in registros], dtype=float)
    janela = min(200, len(recompensas))
    media = np.convolve(recompensas, np.ones(janela)/janela, mode='valid')
    plt.figure(figsize=(8, 4))
    plt.plot(episodios[janela-1:], media)
    plt.xlabel('Partidas de treinamento')
    plt.ylabel('Recompensa média (tentos)')
    plt.title(f'Evolução da recompensa ({janela} partidas)')
    plt.tight_layout()
    plt.savefig(pasta / 'grafico_recompensa.png', dpi=140)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot([a[0] for a in avaliacoes], [a[1]*100 for a in avaliacoes], marker='o')
    plt.ylim(0, 100)
    plt.xlabel('Partidas de treinamento')
    plt.ylabel('Vitórias na avaliação (%)')
    plt.title('PPO: avaliação sem exploração')
    plt.tight_layout()
    plt.savefig(pasta / 'grafico_vitorias.png', dpi=140)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Treinamento didático do PPO no Truco')
    parser.add_argument('--rapido', action='store_true', help='300 partidas para estudar')
    parser.add_argument('--episodios', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--avaliacao-partidas', type=int, default=200,
                        help='quantas partidas em cada ponto da curva (padrão: 200)')
    parser.add_argument('--final-partidas', type=int, default=2000,
                        help='partidas separadas para avaliação final (padrão: 2000)')
    parser.add_argument('--saida', type=Path, default=None)
    args = parser.parse_args()
    if args.rapido:
        args.episodios = 300
        if args.final_partidas == 2000:
            args.final_partidas = 100  # demonstração rápida, não resultado definitivo
    if args.episodios <= 0 or args.final_partidas <= 0 or args.avaliacao_partidas <= 0:
        parser.error("--episodios, --avaliacao-partidas e --final-partidas devem ser positivos")
    if args.saida is None:
        args.saida = RAIZ / 'resultados' / ('teste_rapido' if args.rapido else 'treino_final')
    args.saida.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    ambiente = TrucoEnv()
    ambiente_avaliacao = TrucoEnv()
    agente = AgentePPO(seed=args.seed)
    total_passos = 0
    treino = []
    avaliacoes = []
    intervalo = 100 if args.rapido else 500
    partidas_avaliacao = 100 if args.rapido else args.avaliacao_partidas

    inicio_treino = perf_counter()
    tempo_avaliacoes = 0.0

    # Uma PARTIDA inteira = um episódio; um PASSO = uma decisão do agente.
    for ep in range(1, args.episodios + 1):
        estado, info = ambiente.reset(seed=args.seed * 10_000_000 + ep)
        terminou = False
        recompensa_partida = 0

        while not terminou:
            # 1) Observar, escolher e agir no jogo.
            acao, log_prob, valor = agente.decidir(estado, info['mascara'])
            proximo, recompensa, terminou, _, nova_info = ambiente.step(acao)

            # 2) Guardar a experiência (recompensa / 12 para treinar).
            agente.guardar(estado, info['mascara'], acao, recompensa / 12,
                          terminou, log_prob, valor)
            recompensa_partida += recompensa
            estado, info = proximo, nova_info
            total_passos += 1

            # 3) Atualizar após um rollout completo, mesmo no meio de uma partida.
            if len(agente.memoria) >= agente.rollout:
                agente.aprender(proximo, terminou)

        # Aproveita o último rollout parcial antes da avaliação final.
        if ep == args.episodios and agente.memoria:
            agente.aprender(estado, terminou)
        treino.append((ep, recompensa_partida, total_passos, agente.updates))
        if ep == 1 or ep % intervalo == 0 or ep == args.episodios:
            inicio_avaliacao = perf_counter()
            taxa = avaliar(agente, ambiente_avaliacao, partidas_avaliacao)
            tempo_avaliacoes += perf_counter() - inicio_avaliacao
            avaliacoes.append((ep, taxa))
            print(f'Partida {ep:5} | passos={total_passos} '
                  f'| vitórias={taxa:.1%} | retorno={recompensa_partida:+.0f}', flush=True)

    # 4) Avaliar em partidas NOVAS e guardar os critérios de reprodução.
    tempo_treino_com_avaliacoes = perf_counter() - inicio_treino
    inicio_final = perf_counter()
    resultado_final = avaliar(agente, ambiente_avaliacao, args.final_partidas,
                             primeira_seed=2_000_000)
    tempo_avaliacao_final = perf_counter() - inicio_final
    versao_gym = getattr(gymnasium, '__version__', 'desconhecida')
    proveniencia = f'PPO treinado do zero; Gymnasium: {versao_gym}; PyTorch: {torch.__version__}'
    (args.saida / 'final.json').write_text(
        json.dumps({'semente_treinamento': args.seed, 'episodios': args.episodios,
                    'partidas': args.final_partidas, 'taxa_vitoria': resultado_final,
                    'proveniencia': proveniencia, 'total_passos': total_passos,
                    'updates': agente.updates},
                   indent=2, ensure_ascii=False), encoding='utf-8')
    (args.saida / 'config.json').write_text(
        json.dumps({'seed': args.seed, 'episodios': args.episodios,
                    'partidas_avaliacao_final': args.final_partidas, 'partidas_por_avaliacao_periodica': partidas_avaliacao, 'rollout': agente.rollout,
                    'recompensa_escala': '1/12', 'gamma': agente.gamma,
                    'lote': agente.lote, 'epocas': agente.epocas, 'gae_lambda': agente.lam,
                    'clip': agente.clip, 'entropia': agente.entropia, 'coef_critic': agente.coef_critic,
                    'learning_rate': agente.lr, 'grad_clip': agente.grad_clip, 'intervalo_avaliacao': intervalo,
                    'torch': str(torch.__version__), 'numpy': np.__version__,
                    'python': platform.python_version(), 'gymnasium': versao_gym,
                    'dispositivo': 'cpu', 'threads_torch': torch.get_num_threads(),
                    'tempo_treino_s': tempo_treino_com_avaliacoes - tempo_avaliacoes,
                    'tempo_avaliacoes_periodicas_s': tempo_avaliacoes,
                    'tempo_avaliacao_final_s': tempo_avaliacao_final,
                    'tempo_treino_com_avaliacoes_s': tempo_treino_com_avaliacoes},
                   indent=2, ensure_ascii=False), encoding='utf-8')

    # 5) Salvar resultados e os 2 gráficos do treinamento NOVO.
    agente.salvar(args.saida / 'modelo.pt')
    for nome, cabecalho, linhas in (
        ('treino.csv', ('episodio', 'recompensa', 'passos_acumulados', 'updates'), treino),
        ('avaliacao.csv', ('episodio', 'taxa_vitoria'), avaliacoes),
        ('diagnostico.csv', ('update', 'rollout', 'epoca', 'amostras', 'entropia',
          'kl_aproximada', 'fracao_recortada', 'perda_total', 'perda_actor',
          'perda_critic'), agente.diagnostico),
    ):
        with open(args.saida / nome, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(cabecalho)
            writer.writerows(linhas)
    desenhar_graficos(treino, avaliacoes, args.saida)
    print(f'\nAvaliação final: {resultado_final:.1%} em {args.final_partidas} partidas novas')
    print('Pronto! Veja os gráficos em:', args.saida)


if __name__ == '__main__':
    main()
