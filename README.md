# Data Avengers | Análise de Risco de Crédito

Projeto acadêmico desenvolvido para a disciplina **Data Modeling**, do curso **Tecnologia em Banco de Dados** da **Faculdade Impacta**.

A equipe Data Avengers explora dados de crédito e compara modelos de classificação para analisar a variável `status do empréstimo`.

A aplicação também está publicada em: https://impacta-data-avengers-default-detector.streamlit.app/

Demonstração da navegação na aplicação:

![Demonstração da aplicação](assets/demo.gif)

## Fonte dos dados

O conjunto de dados tem como referência o [Credit Risk Dataset no Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset/data).

Para executar a análise, disponibilize o arquivo preparado em:

```text
data/raw/credit_risk_dataset.csv
```

O script espera um CSV separado por ponto e vírgula (`;`), codificado em UTF-8 (com ou sem BOM), com os cabeçalhos em português usados pelo conjunto de dados. Esses nomes são mantidos ao longo da análise e na exportação intermediária. O arquivo disponível neste projeto serve como referência do formato esperado.

## Requisitos

- Python `>=3.12,<3.13`
- Poetry

## Como executar

Na raiz do projeto, instale as dependências (o pacote `default_detector` é instalado também em
desenvolvimento):

```bash
poetry install
```

Execute a análise (gera `artifacts/analysis_results.json`, as figuras em `figures/`, o modelo
`models/best_model.joblib` e o CSV intermediário local
`data/interim/cleaned_credit_risk_dataset.csv`):

```bash
poetry run python -m default_detector.analyze_python
```

## Notebooks

Os notebooks em `notebooks/` reproduzem as fases do CRISP-ML(Q) importando o pacote
`default_detector`, sem duplicar a lógica de análise:

- `01 - business_and_data_understanding.ipynb`: análise exploratória, figuras e treino dos
  modelos.
- `04 - evaluation.ipynb`: avaliação dos modelos, flags de valores ausentes, validação fora da
  distribuição e política de aceite, consumindo os artefatos gerados.

Para executar o notebook de avaliação, gere os artefatos antes e abra o notebook com o kernel
do ambiente do Poetry.

## Aplicativo Streamlit

O projeto inclui um aplicativo Streamlit com duas páginas:

- **Resultados** (`pages/01_resultados.py`): apresenta qualidade dos dados, estatísticas
  descritivas, comparação de modelos, validação cruzada, validação fora da distribuição,
  política de aceite, flags de valores ausentes, visualizações e diagnósticos de subgrupos,
  a partir de `artifacts/analysis_results.json` (gerado automaticamente se ausente).
- **Inferência** (`pages/02_inferencia.py`): seleciona um registro da base por ID ou recebe
  manualmente os dados de um novo cliente, exibe a predição (classe e probabilidade) e aplica
  a política de aceite usando o modelo salvo em `models/best_model.joblib` (treinado e salvo
  automaticamente se ausente).

A classificação e a decisão da política usam o limiar calculado no conjunto de teste,
aplicado ao modelo salvo, treinado na base inteira; é uma aproximação para demonstração,
não uma garantia de produção.
Os campos `tempo de emprego` e `taxa de juros do empréstimo` podem ser marcados como
"não informado", e o formulário valida as demais entradas antes de prever.

Execute o aplicativo:

```bash
poetry run streamlit run app.py
```

## Análises realizadas

- Qualidade dos dados: valores ausentes, duplicatas e verificações de valores inválidos.
- Estatísticas descritivas, cardinalidade, distribuição das classes e outliers pelo método IQR.
- Relações entre o alvo e variáveis categóricas, além de correlações numéricas.
- Pré-processamento em pipelines: imputação e padronização das variáveis numéricas; imputação e codificação one-hot das categóricas.
- Comparação entre Regressão Logística e Random Forest, com divisão estratificada de treino e teste (80/20) e validação cruzada estratificada de cinco folds no conjunto de treino.
- Avaliação por acurácia, precisão, recall, F1, ROC-AUC e average precision; as métricas
  dependentes de limiar usam o limiar da política de 7% de cada modelo; inclui matriz de
  confusão e relatório de classificação.
- Importância por permutação do modelo com maior ROC-AUC no conjunto de teste e diagnósticos de subgrupos.
- Flags de valor ausente para `tempo de emprego` e `taxa de juros do empréstimo`, criadas dentro do pipeline, com ablação comparando os modelos com e sem as flags.
- Validação fora da distribuição por faixas crescentes de `Tempo de histórico de crédito`, com cinco folds expansivos e um holdout único.
- Política de aceite por apetite de risco: maior taxa de aceite que mantém a inadimplência entre os aceitos em até 7%.

A classe `1` é tratada pelo código como a classe positiva. A interpretação de negócio de cada valor de `loan_status` deve seguir a documentação da fonte dos dados.

## Validação e política de aceite

### Flags de valores ausentes

A ausência de `tempo de emprego` é informativa: a inadimplência é de 31,5% entre os registros
sem esse valor, contra 21,5% entre os preenchidos (+10 p.p.). Já a ausência de
`taxa de juros do empréstimo` quase não muda a inadimplência (20,7% contra 21,9%). As duas
flags são criadas pelo `SimpleImputer(add_indicator=True)` dentro do pipeline, sem vazamento.
A ablação mostra o efeito conjunto das flags nas métricas de teste e na validação cruzada, e
os coeficientes da Regressão Logística indicam o peso de cada uma.

### Validação fora da distribuição (proxy temporal)

Os cortes são feitos nas fronteiras entre valores de `Tempo de histórico de crédito`: a janela
de treino cresce e o teste usa apenas valores estritamente maiores. Com os dados atuais, os
folds treinam até os valores 3, 4, 6, 8 e 10 e testam as faixas seguintes; o holdout treina
até 8 (77,9% da base) e testa de 9 em diante.

Essa validação é uma **proxy** e tem limitações importantes:

- `Tempo de histórico de crédito` tem correlação de 0,86 com `idade`, então o teste mede a
  capacidade de extrapolar para clientes mais velhos ou com histórico mais longo, e não a
  passagem real do tempo.
- O modelo não vê no treino valores de histórico que aparecem no teste; a Random Forest não
  extrapola para fora da faixa observada, o que torna o cenário conservador.
- Os cortes não simulam safras de crédito nem mudanças macroeconômicas.

### Política de aceite

A meta escolhida é de **até 7% de inadimplência entre os aceitos**, definida por apetite de
risco. Aceitando os pedidos de menor probabilidade até o limiar, o maior aceite que respeita a
meta foi de 82% no teste (6,87% de inadimplência), 81,8% em média na validação cruzada, entre
81% e 84% nos folds fora da distribuição e 84% no holdout (6,95% de inadimplência). A curva de
aceite registra, para cada taxa, o limiar, a inadimplência entre aceitos, a fração de
inadimplentes rejeitados e o lucro em dois cenários de perda (LGD de 60% e de 100% do valor
emprestado).

As métricas de classificação dependentes de limiar (acurácia, precisão, recall, F1, matriz de
confusão e diagnósticos de subgrupo) usam esse mesmo corte: no teste, a Random Forest atinge
0,926 de acurácia, 0,899 de precisão, 0,742 de recall e 0,813 de F1 no limiar de 0,542.
ROC-AUC e average precision não dependem de limiar e permanecem 0,932 e 0,883.

## Limitações e próximos passos

- As probabilidades do modelo não são calibradas; trate o limiar da política como uma
  aproximação para demonstração.
- O limiar foi escolhido no conjunto de teste; as métricas de classificação nesse mesmo
  conjunto ficam otimistas. Na validação cruzada e fora da distribuição, o limiar é
  recalculado dentro de cada fold.
- A validação fora da distribuição é uma proxy e não substitui safras reais nem mudanças
  macroeconômicas.
- O dataset não informa a perda real nem o prazo do empréstimo. Os cenários de LGD são
  hipóteses para justificar a meta e não devem ser lidos como previsão de lucro.
- Próximos passos: calibrar as probabilidades, monitorar drift de dados e de probabilidade e
  validar a política com safras reais e com o custo de oportunidade de recusar bons clientes.

## Arquivos gerados

- `artifacts/analysis_results.json`: métricas, estatísticas, verificações de qualidade, importância das variáveis, diagnósticos por subgrupo, ablação das flags, validação fora da distribuição e política de aceite.
- `models/best_model.joblib`: pipeline treinado na base completa para inferência.
- `data/interim/cleaned_credit_risk_dataset.csv`: CSV exportado localmente (ignorado pelo git) com os nomes originais das colunas em português. A imputação usada nos modelos não é aplicada a essa exportação.
- `figures/01_target_distribution.png`: distribuição do alvo.
- `figures/02_numeric_by_target.png`: variáveis numéricas por classe.
- `figures/03_correlation.png`: correlação entre variáveis numéricas e o alvo.
- `figures/04_categorical_payment_rates.png`: média do alvo por categoria.
- `figures/05_roc_curves.png`: curvas ROC no conjunto de teste.
- `figures/06_permutation_importance.png`: importância por permutação.
- `figures/07_oot_auc.png`: ROC-AUC por fold da validação fora da distribuição.
- `figures/08_acceptance_curve.png`: curva da política de aceite.

## Estrutura do projeto

```text
.
├── app.py
├── analyze_python.py
├── artifacts/
│   └── analysis_results.json
├── assets/
│   └── demo.gif
├── data/
│   ├── interim/          # gerado localmente, ignorado pelo git
│   └── raw/
│       └── credit_risk_dataset.csv
├── default_detector/
│   ├── analysis.py
│   ├── analyze_python.py
│   ├── charts.py
│   ├── plots.py
│   └── app/              # auxiliares das páginas Streamlit
├── figures/
├── models/
│   └── best_model.joblib
├── notebooks/
│   ├── 01 - business_and_data_understanding.ipynb
│   └── 04 - evaluation.ipynb
├── pages/
│   ├── 01_resultados.py
│   └── 02_inferencia.py
├── tests/
├── poetry.lock
├── pyproject.toml
└── requirements.txt
```

## Testes

Execute a suíte com:

```bash
poetry run pytest
```

Os testes cobrem as funções de análise, os gráficos, os auxiliares do app e a inferência.

## Deploy (Streamlit Cloud)

O aplicativo é publicado a partir do repositório GitHub e usa os artefatos versionados:
`data/raw/credit_risk_dataset.csv`, `models/best_model.joblib`, `artifacts/analysis_results.json`
e `requirements.txt`. O sistema de arquivos do cloud é efêmero e somente-leitura, então o app
não treina modelos nem gera o payload em runtime. Mantenha `requirements.txt` coerente com as
dependências de runtime do `pyproject.toml`.
