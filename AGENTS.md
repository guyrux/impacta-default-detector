# AGENTS.md

Guia para agentes (de código, análise ou documentação) que trabalham neste repositório.

## Visão geral

Projeto acadêmico (Faculdade Impacta, disciplina Data Modeling) de análise de risco de crédito.
Explora o Credit Risk Dataset (Kaggle) e compara modelos de classificação para o alvo
`status do empréstimo`.

Idioma: português (pt-BR) em textos, documentação, rótulos de gráficos, mensagens de erro e
nomes de colunas; nomes de funções, variáveis e chaves de JSON em inglês.

## Metodologia

O projeto segue o **CRISP-ML(Q)** (Cross-Industry Standard Process for Machine Learning with
Quality Assurance). As fases são:

1. Business and Data Understanding
2. Data Preparation
3. Modeling
4. Evaluation
5. Deployment
6. Monitoring and Maintenance

Cada notebook corresponde a uma fase ou etapa da metodologia e é nomeado
`NN - <fase_em_snake_case>.ipynb` (ex.: `01 - business_and_data_understanding.ipynb`).
Novo trabalho deve ser colocado na fase adequada, com garantia de qualidade (validações,
reprodutibilidade, métricas documentadas) em cada etapa.

## Ambiente

- Python `>=3.12,<3.13`, gerenciado com **Poetry** (inclusive no VS Code).
- O pacote `default_detector` é instalado no ambiente também em desenvolvimento:
  `poetry install` (sem `--no-root`).
- Sempre execute comandos com `poetry run ...`.
- Novas dependências: `poetry add <pacote>` (dependências de desenvolvimento com
  `--group dev`). Mantenha `poetry.lock` versionado e não use `pip install` direto.

## Importações

- Importe sempre pelo pacote instalado: `from default_detector.analysis import ...`,
  `from default_detector import plots`.
- Não manipule `sys.path` nem dependa do diretório atual para encontrar o pacote, seja em
  scripts, notebooks ou testes.
- Módulos do pacote devem ser seguros para importação: nada de análise, leitura de dados ou
  gravação de arquivos no nível do módulo. Pontos de entrada ficam em `main()`.

## Estrutura

- `default_detector/analysis.py`: carga, validação, qualidade, estatísticas descritivas,
  modelagem, validação fora da distribuição, política de aceite e geração/gravação do payload
  JSON. Fonte da verdade para as constantes de colunas (`NUM_COLUMNS`, `CAT_COLUMNS`,
  `TARGET_COLUMN`) e para as regras de avaliação (`ACCEPTANCE_TARGET`, `ACCEPTANCE_RATES`,
  `LGD_SCENARIOS`, `EVALUATION_METRICS`). `build_preprocessor()` e `build_estimators()`
  concentram o pré-processamento e os modelos; `distribution_shift_validation()`,
  `acceptance_curve()`, `max_acceptance_for_target()` e `policy_threshold()` produzem as
  seções correspondentes do payload.
- `default_detector/plots.py`: gráficos matplotlib para figuras e notebooks (paleta seaborn
  `rocket`, tema `whitegrid`).
- `default_detector/charts.py`: gráficos Plotly usados pelo aplicativo Streamlit. Quando um
  gráfico precisar aparecer nos dois lugares, mantenha as versões coerentes.
- `default_detector/app/`: auxiliares das páginas do Streamlit, separados por página e por
  tipo de lógica. `common.py` (CSS compartilhado), `results.py` e `results_data.py`
  (interface e obtenção de dados da página Resultados), `inference.py` e
  `inference_logic.py` (interface e lógica pura da página Inferência, incluindo `build_record`,
  `validate_record`, `apply_policy` e `format_display_value`). Sem constantes globais
  `ROOT`/`JSON_PATH`/`MODEL_PATH`: viram parâmetros das funções. Módulos seguros para
  importação, sem efeitos colaterais.
- `app.py` e `pages/`: ponto de entrada e páginas do aplicativo Streamlit
  (`01_resultados.py` e `02_inferencia.py`).
- `analyze_python.py`: shim na raiz que chama `default_detector.analyze_python.main()`;
  preferir executar com `poetry run python -m default_detector.analyze_python`. O módulo do
  pacote reaproveita as funções de `analysis.py` e `plots.py` para gerar JSON, figuras, modelo
  e CSV intermediário, sem duplicar regras de análise.
- `notebooks/`: notebooks das fases do CRISP-ML(Q), nomeados `NN - <fase>.ipynb`. Eles importam
  do pacote, em vez de redefinir a lógica. `04 - evaluation.ipynb` consome os artefatos já
  gerados e não retreina modelos; quando o payload mudar, reexecute-o e salve as saídas no
  próprio notebook.
- `tests/`: testes com pytest.
- `data/raw/`: dados de entrada (`credit_risk_dataset.csv`); `data/interim/`: saídas
  intermediárias.
- `artifacts/analysis_results.json` e `figures/*.png`: saídas geradas e versionadas.

## Dados

- CSV com separador `;`, codificação UTF-8 (com ou sem BOM). Leia com
  `sep=";", encoding="utf-8-sig"`.
- Cabeçalhos em português e com acentos (ex.: `"valor do empréstimo"`,
  `"Percentual da renda comprometido com o empréstimo"`). Não renomeie nem normalize colunas;
  use as constantes de `analysis.py`.
- Alvo binário `status do empréstimo`; a classe `1` é a positiva.
- `data/interim/` é ignorado pelo git (exceto o `.gitkeep`): o CSV intermediário é regenerado
  localmente e não deve ser versionado. O único CSV versionado é
  `data/raw/credit_risk_dataset.csv`, por causa do deploy no Streamlit Cloud. Não faça commit
  de outros dados.

## Convenções de código

- Use `from __future__ import annotations`, type hints e `pathlib.Path`.
- Resolva caminhos a partir da raiz do projeto (`get_project_root`), e não do diretório atual.
- Funções de gráfico seguem a mesma assinatura:
  `(dados, save_path=None, output_dir=None, filename="NN_nome.png", dpi=180) -> Path | None`
  e terminam com `_finalize_plot`. As figuras são numeradas (`01_`, `02_`, ...).
- Reprodutibilidade: `random_state=42`, divisão treino/teste estratificada 80/20 e
  `StratifiedKFold(n_splits=5, shuffle=True)`. Não altere sem motivo explícito.
- Todo o pré-processamento fica dentro de `Pipeline`/`ColumnTransformer`, para evitar
  vazamento de dados. A imputação dos modelos não é aplicada ao CSV exportado em
  `data/interim/`.
- As flags de valor ausente de `tempo de emprego` e `taxa de juros do empréstimo` são criadas
  por `SimpleImputer(add_indicator=True)` dentro do pipeline. Não preencha esses nulos antes
  do pipeline nem desative as flags sem justificar.
- A validação fora da distribuição usa cortes por valor de `Tempo de histórico de crédito`,
  com treino estritamente menor que o teste. Ela é uma proxy da passagem do tempo, não uma
  validação temporal real; não altere os cortes sem motivo explícito.
- A meta de inadimplência entre aceitos (7%) é definida apenas em `ACCEPTANCE_TARGET`. Ao
  alterá-la, atualize os textos de interface, o notebook e o README que citam o percentual.
- As métricas dependentes de limiar (acurácia, precisão, recall, F1, matriz de confusão e
  diagnósticos de subgrupo) usam o limiar da política (`policy_threshold`), não 0,5. A classe
  1 é `prob > limiar`; `apply_policy` aceita `prob <= limiar`. Mantenha os dois coerentes.
- DataFrames exibidos no Streamlit devem ter colunas de tipo único (converta para `str` quando
  misturarem número e texto) para continuar compatível com o Arrow.
- Métricas no JSON são arredondadas (4 casas; importância por permutação com 5) e convertidas
  para tipos nativos (`float`/`int`) antes da serialização. O JSON é gravado com
  `ensure_ascii=False, indent=2`.
- Não altere chaves existentes do payload JSON sem atualizar quem as consome (notebooks,
  README).

## Testes

- Executar: `poetry run pytest`.
- Testes de gráficos usam o backend `Agg` (`matplotlib.use("Agg")`).
- `streamlit.testing.v1.AppTest` pode validar as páginas do app sem abrir o navegador.

## Deploy (Streamlit Cloud)

O aplicativo Streamlit é hospedado no [Streamlit Community Cloud](https://share.streamlit.io)
a partir do repositório GitHub. Como o sistema de arquivos do cloud é efêmero e
somente-leitura, os seguintes arquivos são versionados propositalmente (exceção à regra
de não commitar dados):

- `data/raw/credit_risk_dataset.csv`: dataset de entrada.
- `models/best_model.joblib`: modelo treinado para inferência.
- `artifacts/analysis_results.json`: payload de métricas e estatísticas.
- `requirements.txt`: dependências de runtime instaladas pelo cloud. Mantenha-o coerente com
  as dependências de runtime do `pyproject.toml`.

Não remova esses arquivos do versionamento sem atualizar o `app.py` e as páginas em
`pages/`, pois o app não consegue gerá-los ou treiná-los em runtime no cloud.

## Cuidados

- Regenerar a análise sobrescreve `figures/`, `artifacts/analysis_results.json`,
  `models/best_model.joblib` e o CSV local em `data/interim/`. Só faça isso quando for
  intencional e revise o diff dos arquivos versionados.
- Mensagens de commit seguem Conventional Commits em inglês (`feat:`, `chore:`, ...).
