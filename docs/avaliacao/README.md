# Teste, avaliação e resultados

[Voltar ao README principal](../../README.md)

## Como o teste avança

O Experimento 03 usa uma **janela de treino incremental** por temporada. Com janela inicial de 15, o primeiro treino usa os jogos de 1 a 15 e o teste usa o jogo 16. O treino seguinte inclui o jogo 16 e testa o 17. O gerador repete esse processo com janelas iniciais de 5, 10 e 15 e encerra o loop antes da última partida da temporada. [Geração dos pares de treino e teste](../../utils/experimento_03.py#L94)

No *stack*, a unidade é a linha do meta-dataset. Dentro de cada temporada e janela, o notebook ordena as previsões dos modelos base, treina com as primeiras linhas e testa a próxima. Depois, incorpora essa linha ao treino do passo seguinte. [Loop do meta-modelo](../../notebooks/stack_ensemble.ipynb)

> [!IMPORTANT]
> O stack começa a prever depois de acumular suas primeiras linhas de treino. Para comparar métodos diretamente, use o mesmo conjunto de partidas em cada temporada e janela.

## Como ler as métricas

O **F1 ponderado** combina o F1 das duas classes, dando a cada uma um peso proporcional ao seu número de jogos. Ele é calculado sobre todas as previsões da temporada para cada configuração. A **acurácia** acompanha a proporção de acertos no mesmo recorte.

Por exemplo, no resumo versionado do stack com Regressão Logística, a média simples do F1 ponderado das 14 temporadas com janela inicial de 15 é **0,6201**. [CSV do experimento](../../results/experimento_04_stack/stack_ensemble_resumo.csv)

## Onde abrir os resultados

| Quero ver | Arquivo ou notebook |
| --- | --- |
| Classes previstas, probabilidades e acurácia acumulada por jogo | [CSVs detalhados dos modelos base](../../results/experimento_03_detalhado/) |
| Desempenho dos classificadores por temporada e janela | [Notebook de benchmark](../../notebooks/experimento_03_benchmark_temporadas_recentes.ipynb) |
| Voto majoritário de pelo menos três dos cinco modelos | [Notebook de voto majoritário](../../notebooks/experimento_03_voto_majoritario.ipynb) |
| Média das probabilidades dos cinco modelos, com limiar de 0,5 | [Notebook de soma de votos](../../notebooks/experimento_03_soma_votos.ipynb) |
| Previsões das variantes de stack e resumo da Regressão Logística | [CSVs de stack](../../results/experimento_04_stack/) |
| Jogos difíceis e padrões de erro | [Notebook de análise de erros](../../notebooks/analise_erros_brutos.ipynb) |
