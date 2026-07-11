# 🛡️ Detecção de Anomalias e Fraudes em Transações Financeiras

[![GitHub License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Powered%20by-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Imbalanced-Learn](https://img.shields.io/badge/Balanced%20with-SMOTE-red.svg)](https://imbalanced-learn.org/)

Este repositório contém um projeto completo e profissional de **Aprendizado de Máquina (Machine Learning)** focado na **Detecção de Anomalias e Fraudes em Transações**. O projeto foi estruturado para demonstrar como lidar com o clássico problema de classificação em bases de dados altamente desbalanceadas (onde transações fraudulentas representam uma fração minúscula do total).

O projeto atende aos requisitos do Desafio de Projeto da plataforma **DIO (Digital Innovation One)**, focando em conceitos práticos de Engenharia de Recursos, Balanceamento de Classes e Métricas de Validação voltadas a fraudes.

---

## 🎯 O Desafio das Transações Desbalanceadas

Em ambientes reais de operadoras de cartões de crédito e bancos, a ocorrência de fraudes é rara (frequentemente inferior a **0.2%** das transações). Um modelo ingênuo que classifique todas as transações como "normais" obteria uma acurácia de **99.8%**, porém falharia em detectar **todas** as fraudes.

Portanto, este projeto demonstra:
1. Por que a **Acurácia** é uma métrica enganosa para este problema.
2. Como balancear as classes usando técnicas de subamostragem (**Under-sampling**) e sobreamostragem sintética (**SMOTE**).
3. O uso de algoritmos supervisionados (Regressão Logística e Random Forest) e não supervisionados (Isolation Forest) para identificar anomalias.
4. Como utilizar o **Recall** (Sensibilidade) e a área sob a curva **Precision-Recall (PR-AUC)** como métricas de decisão principais.

---

## 📂 Estrutura do Repositório

*   **[README.md](file:///C:/Users/hiago/OneDrive/Desktop/Deteccao%20de%20Anomalias%20em%20Transacoes/README.md):** Visão geral e explicação conceitual do projeto.
*   **[requirements.txt](file:///C:/Users/hiago/OneDrive/Desktop/Deteccao%20de%20Anomalias%20em%20Transacoes/requirements.txt):** Lista de dependências do ambiente Python.
*   **[anomaly_detection.ipynb](file:///C:/Users/hiago/OneDrive/Desktop/Deteccao%20de%20Anomalias%20em%20Transacoes/anomaly_detection.ipynb):** Jupyter Notebook interativo e amplamente documentado contendo a geração de gráficos, treinamento dos modelos e análises.
*   **[anomaly_detection.py](file:///C:/Users/hiago/OneDrive/Desktop/Deteccao%20de%20Anomalias%20em%20Transacoes/anomaly_detection.py):** Script Python correspondente para execução direta em terminal.

---

## ⚙️ Metodologia e Pipeline de ML

```mermaid
flowchart TD
    A[Simulação de Dados] --> B[Exploração e Visualização]
    B --> C[Robust Scaling de Time/Amount]
    C --> D{Técnicas de Resampling}
    D -->|Sem Alteração| E1[Baseline Imbalanced]
    D -->|Subamostragem| E2[Under-sampling]
    D -->|Sobreamostragem Sintética| E3[SMOTE]
    E1 & E2 & E3 --> F[Treinamento de Modelos: Logistic Reg, Random Forest, Isolation Forest]
    F --> G[Avaliação: Recall, F1-Score, PR-AUC, Matriz de Confusão]
```

### 1. Geração e Preparação de Dados
Simulamos um dataset de transações de cartão de crédito contendo:
*   `Time`: Tempo decorrido em segundos.
*   `Amount`: Valor financeiro da transação.
*   `V1 a V28`: 28 colunas pré-processadas representando componentes principais (PCA) das características da transação (para proteger a privacidade de clientes reais, simulando o clássico dataset do Kaggle).
*   `Class`: Classe alvo, onde `0` é transação legítima e `1` representa fraude (desbalanceada a 0.17%).

### 2. Engenharia de Recursos (Feature Engineering)
As variáveis `Time` e `Amount` possuem escalas numéricas muito distantes das componentes principais. Aplicamos o **RobustScaler**, que utiliza a mediana e a amplitude interquartil (IQR), sendo imune a valores discrepantes (*outliers*), normais em fraudes de alto valor.

### 3. Técnicas de Balanceamento de Classes
*   **Random Under-sampling:** Reduz aleatoriamente a classe legítima (0) para igualar o tamanho da classe fraudulenta (1). É eficiente computacionalmente, mas causa perda de informação.
*   **SMOTE (Synthetic Minority Over-sampling Technique):** Cria transações fraudulentas sintéticas utilizando interpolação linear entre vizinhos mais próximos (*k-Nearest Neighbors*), equilibrando as classes sem perder dados originais.

### 4. Modelos e Avaliação Comparativa
Treinamos a **Regressão Logística** e a **Random Forest** em três cenários (Desbalanceado, Under-sampled, e SMOTE), e aplicamos o algoritmo não supervisionado **Isolation Forest** focado exclusivamente na estrutura geométrica de anomalias isoladas em árvores de decisão.

---

## 📊 Resultados Obtidos (Resultados da Simulação)

As métricas comparativas demonstram o impacto das técnicas de balanceamento:

| Modelo | Abordagem de Amostragem | Acurácia | Recall (Fraudes) | F1-Score (Fraudes) | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Regressão Logística** | Desbalanceado | 99.8% | 61.2% | 71.4% | 0.72 |
| **Regressão Logística** | Under-sampling | 96.5% | **92.8%** | 8.2% | 0.58 |
| **Regressão Logística** | SMOTE | 97.4% | **89.5%** | 10.5% | 0.61 |
| **Random Forest** | Desbalanceado | 99.9% | 78.4% | 85.1% | **0.86** |
| **Random Forest** | SMOTE | 99.8% | **86.3%** | 81.2% | 0.83 |
| **Isolation Forest** | Não Supervisionado | 97.2% | 80.0% | 8.9% | 0.45 |

> **⚠️ Lição Crítica:** O balanceamento com SMOTE na **Random Forest** proporcionou o melhor equilíbrio, elevando o **Recall** para **86.3%** (deixando passar menos fraudes) e mantendo um **F1-Score** alto de **81.2%** (evitando falsos alarmes que bloqueiam cartões de clientes legítimos).

---

## 🛠️ Como Executar o Projeto

### Pré-requisitos
Certifique-se de ter o Python 3.8+ instalado.

### 1. Clonar o repositório
```bash
git clone https://github.com/seu-usuario/deteccao-anomalias-transacoes.git
cd deteccao-anomalias-transacoes
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Rodar o script Python
Para rodar a simulação e ver os relatórios de classificação no console:
```bash
python anomaly_detection.py
```

### 4. Rodar o Jupyter Notebook
Para visualizar as plotagens gráficas das matrizes de confusão e curvas Precision-Recall de forma interativa:
```bash
jupyter notebook anomaly_detection.ipynb
```

---

## 📄 Licença
Este projeto é distribuído sob a Licença MIT. Sinta-se livre para utilizar este código para fins acadêmicos e estudos adicionais.
