# Autenticação de Cédulas – MVP de Machine Learning

**English:** Full-stack academic MVP for binary banknote authentication (genuine vs forged) from four wavelet-derived features, using the UCI Banknote Authentication dataset. REST API (Flask), static frontend, reproducible notebook, and pytest suite.

MVP full-stack para classificação binária de cédulas genuínas vs falsificadas usando características derivadas de wavelet.

## Descrição do Problema

O projeto aborda o problema de **autenticação de cédulas**: dada uma amostra com quatro métricas extraídas de imagens (variância, assimetria, curtose e entropia da transformada wavelet), o sistema classifica se a cédula é genuína (0) ou falsificada (1). O dataset utilizado é o Banknote Authentication da UCI, com 1.372 amostras e quatro atributos numéricos.

## Tecnologias Utilizadas

- **Backend**: Python, Flask, joblib, scikit-learn, numpy, pandas
- **Frontend**: HTML, CSS, JavaScript (vanilla)
- **ML**: scikit-learn, joblib
- **Testes**: pytest

## Estrutura do Projeto

```
ml-mvp/                    # raiz do repositório
  README.md
  .gitignore
backend/
  app.py                   # API Flask com /health e /predict
  requirements.txt
  model/
    model.pkl              # modelo treinado (obrigatório para demo e testes de desempenho)
    .gitkeep               # mantém a pasta no Git se o .pkl for regenerado localmente
  tests/
    conftest.py            # ajusta PYTHONPATH para pytest
    test_api.py            # testes da API
    test_model_performance.py  # testes de desempenho do modelo
frontend/
  index.html
  style.css
  script.js
notebook/
  banknote_classification.ipynb   # treinamento, EDA e exportação do modelo
  .gitkeep
```

**Artefato do modelo:** o arquivo versionado usado pela API e pelos testes é **`backend/model/model.pkl`**. Ao executar o notebook na pasta `notebook/`, o `joblib.dump` pode criar `notebook/model.pkl` localmente; copie-o para `backend/model/` conforme a seção abaixo (esse caminho local opcional está no `.gitignore` para evitar duplicata no repositório).

## Gerar o modelo (`model.pkl`) — obrigatório para avaliação e vídeo

Sem `backend/model/model.pkl`, a API responde com **`model_loaded: false`** e usa predição **mock** (não é o modelo treinado). Os testes de desempenho também falham se o arquivo estiver ausente.

1. Abra [`notebook/banknote_classification.ipynb`](notebook/banknote_classification.ipynb) no Jupyter, VS Code ou Google Colab.
2. Defina o diretório de trabalho como a pasta **`notebook/`** (o `joblib.dump` grava `model.pkl` no diretório atual).
3. Execute **todas** as células até a seção de exportação.
4. Copie o arquivo gerado para o backend:

   ```bash
   cp notebook/model.pkl backend/model/model.pkl
   ```

**Executar o notebook na linha de comando** (exige internet para baixar o CSV da UCI):

```bash
cd notebook
pip install nbconvert ipykernel
jupyter nbconvert --to notebook --execute banknote_classification.ipynb --inplace
cp model.pkl ../backend/model/model.pkl
```

O modelo deve ser o **pipeline completo** (pré-processamento + classificador) com `.predict(X)` para array de formato `(1, 4)` e colunas nesta ordem: **variance, skewness, curtosis, entropy**.

## Como Executar

### Backend

```bash
cd backend
pip install -r requirements.txt
python app.py
```

O servidor sobe em `http://127.0.0.1:5000`.

**Alternativa** com a CLI do Flask (se `python app.py` não for usado):

```bash
cd backend
export FLASK_APP=app
flask run --host 127.0.0.1 --port 5000
```

### Frontend

Na **raiz** do repositório:

```bash
python -m http.server 8080
```

Acesse `http://127.0.0.1:8080/frontend/` no navegador (o frontend chama a API em `http://127.0.0.1:5000`).

### Testes

```bash
cd backend
pytest tests/ -v
```

- **test_api.py**: `/health`, `/predict` com validação (campos ausentes, JSON inválido, valores não numéricos).
- **test_model_performance.py**: recria o mesmo holdout do notebook, carrega `backend/model/model.pkl` e exige acurácia e F1 **≥ 0,95**.

**Requisitos:** `test_model_performance.py` **baixa o dataset pela URL da UCI** — é necessário **acesso à internet**. Sem `model.pkl`, o pytest falha com mensagem explícita pedindo o arquivo.

## Checklist rápido antes de gravar o vídeo

- [ ] `backend/model/model.pkl` presente.
- [ ] `python app.py` rodando; `GET /health` retorna `{"ok": true}`.
- [ ] Frontend aberto; uma predição mostra **Cédula autêntica** ou **Cédula falsificada** e a resposta JSON tem **`model_loaded: true`**.
- [ ] `pytest tests/ -v` com rede ativa passa por completo.

## Resultados do Machine Learning

### Modelo Selecionado

- **KNN** (K-Nearest Neighbors) com `n_neighbors=15` e `weights=distance`.

### Métricas no Conjunto de Teste

| Métrica   | Valor  |
|----------|--------|
| Acurácia | 1,0000 |
| Precisão | 1,0000 |
| Recall   | 1,0000 |
| F1-score | 1,0000 |

### Comparativo dos Modelos

| Modelo        | Acurácia | F1-score | Observação                |
|---------------|----------|----------|---------------------------|
| KNN           | 1,0000   | 1,0000   | Desempenho perfeito       |
| SVM           | 1,0000   | 1,0000   | Desempenho perfeito       |
| Árvore de Decisão | 0,9927 | 0,9919   | Muito forte               |
| Naive Bayes Gaussiano | 0,8582 | 0,8382 | Abaixo dos demais         |

## Notebook Colab

O notebook na pasta `notebook/` contém o fluxo completo de treinamento:

- Carregamento do dataset Banknote Authentication
- Análise exploratória
- Treinamento e ajuste de hiperparâmetros (KNN, Árvore de Decisão, Naive Bayes, SVM)
- Avaliação e comparação dos modelos
- Exportação do melhor modelo para `model.pkl`

Abra `notebook/banknote_classification.ipynb` no Google Colab ou Jupyter para executar o treinamento e gerar o arquivo de modelo.

## Contrato da API

### GET /health

Resposta: `{ "ok": true }`

### POST /predict

**Requisição** (campos obrigatórios):
```json
{
  "variance": 3.6216,
  "skewness": 8.6661,
  "curtosis": -2.8073,
  "entropy": -0.44699
}
```

**Resposta** (sucesso):
```json
{
  "prediction": 0,
  "ok": true,
  "model_loaded": true
}
```

- `prediction`: 0 = cédula autêntica, 1 = cédula falsificada
- `model_loaded`: `true` se o modelo foi carregado, `false` se está em modo mock

Em caso de erro de validação (campos ausentes ou inválidos), retorna HTTP 400 com `{ "ok": false, "error": "mensagem" }`.
