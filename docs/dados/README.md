# Extração e preparação dos dados

[Voltar ao README principal](../../README.md)

O projeto parte de um [dump SQL](../../utils/dataset/data-set.sql) que inclui a tabela `jogos`, com data, temporada (`ano`), rodada, fase, equipes, placares e estatísticas de mandante e visitante em JSON.

## Do banco aos CSVs

1. **Consultar os jogos.** `get_jogos_temporada()` retorna as partidas da temporada em ordem de data. [`utils/dados.py`](../../utils/dados.py#L149)
2. **Calcular os atributos pré-jogo.** `formatar_medias()` busca o histórico de cada equipe na mesma temporada, escolhe até os últimos `K` jogos e calcula a média de cada estatística. [`utils/dados.py`](../../utils/dados.py#L71)
3. **Montar os pares de treino e teste.** `gerar_arquivos_treino_teste()` transforma as médias em colunas, calcula o alvo `resultado` pelo placar (`1` para vitória do mandante, `0` para vitória do visitante) e grava um par de CSVs por etapa. [`utils/experimento_03.py`](../../utils/experimento_03.py#L94)

> [!IMPORTANT]
> A consulta das médias usa `data < data_jogo`. As estatísticas do próprio jogo ficam fora dos atributos usados para prevê-lo. Sem histórico para uma equipe, o gerador preenche suas estatísticas com zero.

Cada linha traz **28 médias por equipe**, além de rodada e fase. Os CSVs também guardam o alvo e os metadados da partida. O gerador do Experimento 03 usa o mesmo valor de 5, 10 ou 15 para o limite de jogos no cálculo da média e para o tamanho inicial do treino.

```text
data/experimento_03/<janela>/<temporada>/<n_treino>-1/treino_<n>.csv
data/experimento_03/<janela>/<temporada>/<n_treino>-1/teste_<n>.csv
```

## Como regenerar os dados

Na raiz do repositório, instale as dependências da extração no seu ambiente Python. Importe o dump em um banco local dedicado, pois ele recria as tabelas incluídas.

```bash
python -m pip install pandas python-dotenv mysql-connector-python
mysql -u seu_usuario -p -e "CREATE DATABASE nbb_stack"
mysql -u seu_usuario -p nbb_stack -e "source utils/dataset/data-set.sql"
```

Crie um `.env` na raiz com os dados da sua conexão. Use o mesmo nome de banco escolhido na importação.

```dotenv
DB_HOST=127.0.0.1
DB_USER=seu_usuario
DB_PASSWORD=sua_senha
DB_DATABASE=nbb_stack
```

```bash
python utils/experimento_03.py
```

Se já tiver os CSVs em `data/experimento_03/`, siga para o [treinamento](../treinamento/README.md).
