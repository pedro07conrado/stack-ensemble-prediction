# Stack Ensemble para previsão de jogos do NBB

Projeto de TCC sobre a **previsão de vitória do mandante** no Novo Basquete Brasil. O estudo usa estatísticas pré-jogo de 14 temporadas para comparar cinco classificadores, duas estratégias de votação e variantes de *stacking*.

[Leia o TCC de Pedro Conrado Negreiro da Silva (PDF)](https://github.com/user-attachments/files/36516897/TCC___Pedro_Conrado_Negreiro_da_Silva._revisao_2.pdf)

## Como funciona

**MySQL → médias dos jogos anteriores → treino incremental → probabilidades dos modelos base → meta-modelo**

> [!IMPORTANT]
> O teste avança **um jogo por vez**. Os modelos base treinam com as partidas anteriores da temporada, e o meta-modelo aprende com as previsões já geradas e seus resultados.

| Quero entender | Onde começar |
| --- | --- |
| Como os jogos saem do banco e viram atributos pré-jogo | [Extração e preparação dos dados](docs/dados/README.md) |
| Como os modelos são treinados e o *stack* combina suas probabilidades | [Treinamento e arquiteturas](docs/treinamento/README.md) |
| Como o próximo jogo é testado e onde consultar as métricas | [Teste, avaliação e resultados](docs/avaliacao/README.md) |

Os CSVs versionados permitem consultar as [previsões dos modelos base](results/experimento_03_detalhado/) e os [resultados do stack](results/experimento_04_stack/) diretamente no GitHub.

## Arquiteturas

### Stack ensemble

![Arquitetura do stack ensemble](docs/imagens/stack_ensemble.png)

### Stack ensemble enriquecido

![Arquitetura do stack ensemble enriquecido](docs/imagens/stack_ensemble_enriquecido.png)
