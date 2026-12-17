# Treinamento e arquiteturas

[Voltar ao README principal](../../README.md)

## 1. Treinar os modelos base

O [Experimento 03](../../scripts/experimento_03_detalhado.py) lê os pares de CSVs por temporada e janela. A cada par, executa cinco classificadores sobre os 58 atributos pré-jogo: [SVM](../../scripts/svm.py), [KNN](../../scripts/knn.py), [Extra Trees](../../scripts/extraTress.py), [Regressão Logística](../../scripts/regressao_logistica.py) e [LightGBM](../../scripts/lightGbm.py).

O ajuste de hiperparâmetros usa `GridSearchCV` dentro do conjunto de treino de cada etapa. O teste gera uma classe prevista e uma probabilidade de vitória do mandante. O script registra ambas em [`results/experimento_03_detalhado/`](../../results/experimento_03_detalhado/).

Para repetir esta etapa, use os [CSVs preparados](../dados/README.md) e execute a partir da raiz. Os notebooks registram Python 3.12.4.

```bash
python -m pip install numpy pandas scikit-learn lightgbm matplotlib notebook xgboost
python scripts/experimento_03_detalhado.py
```

## 2. Construir o meta-dataset

O notebook [`meta-dataset.ipynb`](../../notebooks/meta-dataset.ipynb) cruza os CSVs detalhados pela chave da partida dentro de cada janela e mantém os jogos presentes nas cinco saídas. Cada linha reúne as cinco probabilidades e o resultado observado, que serve de alvo no treinamento. [`meta_dataset_stack.csv`](../../results/experimento_04_stack/meta_dataset_stack.csv)

> [!IMPORTANT]
> Cada probabilidade do meta-dataset vem de uma **previsão no conjunto de teste** do respectivo modelo base. Isso permite treinar o meta-modelo com previsões geradas antes de incorporar o resultado daquele jogo ao treino.

## 3. Treinar o meta-modelo

Abra o Jupyter a partir da pasta `notebooks/`, pois os notebooks resolvem os caminhos dos CSVs a partir dali. Para explorar o stack com os artefatos versionados, comece pelo meta-dataset ou abra diretamente o notebook da variante desejada.

```bash
cd notebooks
python -m notebook
```

| Variante | Entradas do meta-modelo | Implementação |
| --- | --- | --- |
| Stack com Regressão Logística | 5 probabilidades | [`stack_ensemble.ipynb`](../../notebooks/stack_ensemble.ipynb) |
| Stack com XGBoost | 5 probabilidades | [`stack_ensemble_xgboost.ipynb`](../../notebooks/stack_ensemble_xgboost.ipynb) |
| Stack enriquecido com Regressão Logística | 5 probabilidades + 58 atributos pré-jogo recuperados dos CSVs de teste | [`stack_ensemble_reabastecido.ipynb`](../../notebooks/stack_ensemble_reabastecido.ipynb) |

### Arquiteturas

**Stack ensemble**

![Cinco modelos base geram probabilidades para treinar o meta-modelo](https://github.com/user-attachments/assets/b651a94d-d127-4f67-8232-02ca8a1078a3)

**Stack ensemble enriquecido**

![O meta-modelo recebe as probabilidades dos modelos base e os atributos pré-jogo](https://github.com/user-attachments/assets/3ef65ed9-0221-4bce-b167-cba2b6461e10)

Veja como as variantes são comparadas no [guia de teste e avaliação](../avaliacao/README.md).
