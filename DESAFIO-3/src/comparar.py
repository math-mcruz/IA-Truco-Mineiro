"""Exporta dados reais para os gráficos e a tabela, sem alterar ou retreinar o DQN."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent


def ler(pasta, arquivo):
    with (pasta / arquivo).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def exportar(caminho, cabecalho, linhas):
    with caminho.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(cabecalho)
        writer.writerows(linhas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dqn', type=Path, default=RAIZ.parent/'DESAFIO-2/resultados/treino_final')
    parser.add_argument('--ppo', type=Path, default=RAIZ/'resultados/treino_final')
    parser.add_argument('--saida', type=Path, default=RAIZ/'resultados/comparacao')
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    resumo, curvas, recompensas = {}, {}, {}
    for nome, pasta in [('DQN', args.dqn), ('PPO', args.ppo)]:
        treino, aval = ler(pasta, 'treino.csv'), ler(pasta, 'avaliacao.csv')
        final = json.loads((pasta/'final.json').read_text(encoding='utf-8'))
        config = json.loads((pasta/'config.json').read_text(encoding='utf-8'))
        ep = np.array([int(r['episodio']) for r in treino])
        r = np.array([float(r['recompensa']) for r in treino])
        if len(r) < 200:
            raise ValueError('São necessárias 200 partidas para a média móvel.')
        curvas[nome] = {int(a['episodio']): 100*float(a['taxa_vitoria']) for a in aval}
        recompensas[nome] = dict(zip(ep[199:], np.convolve(r, np.ones(200)/200, mode='valid')))
        resumo[nome] = dict(seed=config['seed'], episodios=len(ep),
            recompensa_inicial=float(r[:200].mean()), recompensa_final=float(r[-200:].mean()),
            vitoria_inicial=float(aval[0]['taxa_vitoria']),
            vitoria_ultima_avaliacao=float(aval[-1]['taxa_vitoria']),
            vitoria_final=float(final['taxa_vitoria']), partidas_avaliacao_final=final['partidas'],
            partidas_por_avaliacao_periodica=config['partidas_por_avaliacao_periodica'],
            total_passos=final.get('total_passos'), updates=final.get('updates'),
            tempo_treino_s=config.get('tempo_treino_s'))
    for campo in ('seed', 'episodios', 'partidas_avaliacao_final', 'partidas_por_avaliacao_periodica'):
        if resumo['DQN'][campo] != resumo['PPO'][campo]:
            raise ValueError(f'Protocolos diferentes: {campo}')
    if curvas['DQN'].keys() != curvas['PPO'].keys():
        raise ValueError('Episódios de avaliação diferentes.')
    exportar(args.saida/'avaliacao_comparativa.csv', ('episodio', 'dqn_pct', 'ppo_pct'),
             ((ep, curvas['DQN'][ep], curvas['PPO'][ep]) for ep in sorted(curvas['DQN'])))
    exportar(args.saida/'recompensa_comparativa.csv', ('episodio', 'dqn_tentos', 'ppo_tentos'),
             ((ep, recompensas['DQN'][ep], recompensas['PPO'][ep]) for ep in sorted(recompensas['DQN'])))
    exportar(args.saida/'tabela_final.csv', ('algoritmo','seed','episodios','partidas_avaliacao','vitorias','taxa_vitoria_pct'),
             ((nome, x['seed'], x['episodios'], x['partidas_avaliacao_final'],
               round(x['vitoria_final']*x['partidas_avaliacao_final']), 100*x['vitoria_final'])
              for nome,x in resumo.items()))
    resumo['limitacoes'] = ('Uma seed por algoritmo; sem estimativa de variabilidade entre treinos. '
        'A recompensa de treino incorpora explorações diferentes e não mede velocidade de aprendizado comparável. '
        'Contadores e tempo ausentes no DQN original são nulos, não zero.')
    (args.saida/'resumo.json').write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
