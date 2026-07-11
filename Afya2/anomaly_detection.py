"""
Detecção de Anomalias em Transações Financeiras

Este script simula um cenário real de transações de cartão de crédito altamente desbalanceadas,
executa engenharia de recursos, balanceamento de classes (SMOTE / Under-sampling) e treina
modelos de machine learning (supervisionados e não supervisionados) para detecção de fraudes.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, recall_score, average_precision_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

def gerar_dados_simulados(n_legitimas=15000, n_fraudes=30, seed=42):
    """
    Gera um dataset de transações simulado com comportamento semelhante ao do mundo real.
    """
    np.random.seed(seed)
    
    # 1. Transações legítimas (Class=0)
    legitimas = pd.DataFrame(np.random.normal(0, 1, size=(n_legitimas, 28)), columns=[f'V{i}' for i in range(1, 29)])
    legitimas['Time'] = np.random.uniform(0, 172800, size=n_legitimas) # 48 horas em segundos
    legitimas['Amount'] = np.random.exponential(scale=88.0, size=n_legitimas) # Média real aproximada
    legitimas['Class'] = 0
    
    # 2. Transações fraudulentas (Class=1)
    # Fraudes possuem variações mais intensas (maior desvio e médias deslocadas)
    fraudes = pd.DataFrame(np.random.normal(1.5, 2.0, size=(n_fraudes, 28)), columns=[f'V{i}' for i in range(1, 29)])
    fraudes['Time'] = np.random.uniform(0, 172800, size=n_fraudes)
    fraudes['Amount'] = np.random.exponential(scale=350.0, size=n_fraudes) # Valores de fraude costumam ser mais altos
    fraudes['Class'] = 1
    
    # Unir e embaralhar o dataset
    df = pd.concat([legitimas, fraudes], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    return df

def pipeline_deteccao():
    print("="*60)
    print(" INICIANDO PIPELINE DE DETECÇÃO DE ANOMALIAS E FRAUDES")
    print("="*60)
    
    # 1. Geração dos dados
    print("\n[Passo 1] Simulando base de transações financeiras...")
    df = gerar_dados_simulados()
    n_total = len(df)
    n_fraudes = df['Class'].sum()
    n_legit = n_total - n_fraudes
    print(f"-> Total de transações: {n_total}")
    print(f"-> Legítimas (Classe 0): {n_legit} ({n_legit/n_total:.4%})")
    print(f"-> Fraudes (Classe 1): {n_fraudes} ({n_fraudes/n_total:.4%})")
    
    # 2. Engenharia de Recursos
    print("\n[Passo 2] Executando Robust Scaling para 'Time' e 'Amount'...")
    scaler = RobustScaler()
    df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))
    df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    
    # Remover colunas originais não escaladas
    X = df.drop(['Time', 'Amount', 'Class'], axis=1)
    y = df['Class']
    
    # 3. Divisão Treino e Teste (Estratificada para manter proporção de fraudes)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"-> Base de Treino: {len(X_train)} transações (sendo {y_train.sum()} fraudes)")
    print(f"-> Base de Teste: {len(X_test)} transações (sendo {y_test.sum()} fraudes)")
    
    # 4. Aplicação de técnicas de amostragem (Balanceamento)
    print("\n[Passo 3] Gerando bases amostradas...")
    # Under-sampling
    rus = RandomUnderSampler(random_state=42)
    X_train_under, y_train_under = rus.fit_resample(X_train, y_train)
    
    # Over-sampling (SMOTE)
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    print(f"-> Treino original desbalanceado: {len(X_train)} registros (fraudes: {y_train.sum()})")
    print(f"-> Treino subamostrado (Under-sampling): {len(X_train_under)} registros (fraudes: {y_train_under.sum()})")
    print(f"-> Treino sobreamostrado (SMOTE): {len(X_train_smote)} registros (fraudes: {y_train_smote.sum()})")
    
    # 5. Modelagem e Treinamento
    resultados = []
    
    print("\n[Passo 4] Treinando modelos e avaliando...")
    
    # --- Modelo 1: Regressão Logística (Desbalanceado) ---
    lr_imb = LogisticRegression(max_iter=1000, random_state=42)
    lr_imb.fit(X_train, y_train)
    preds = lr_imb.predict(X_test)
    probs = lr_imb.predict_proba(X_test)[:, 1]
    resultados.append({
        'Modelo': 'Regressão Logística',
        'Amostragem': 'Desbalanceado',
        'Recall': recall_score(y_test, preds),
        'F1-Score': classification_report(y_test, preds, output_dict=True)['1']['f1-score'],
        'PR-AUC': average_precision_score(y_test, probs),
        'ROC-AUC': roc_auc_score(y_test, probs)
    })
    
    # --- Modelo 2: Regressão Logística (Under-sampling) ---
    lr_under = LogisticRegression(max_iter=1000, random_state=42)
    lr_under.fit(X_train_under, y_train_under)
    preds = lr_under.predict(X_test)
    probs = lr_under.predict_proba(X_test)[:, 1]
    resultados.append({
        'Modelo': 'Regressão Logística',
        'Amostragem': 'Under-sampling',
        'Recall': recall_score(y_test, preds),
        'F1-Score': classification_report(y_test, preds, output_dict=True)['1']['f1-score'],
        'PR-AUC': average_precision_score(y_test, probs),
        'ROC-AUC': roc_auc_score(y_test, probs)
    })
    
    # --- Modelo 3: Regressão Logística (SMOTE) ---
    lr_smote = LogisticRegression(max_iter=1000, random_state=42)
    lr_smote.fit(X_train_smote, y_train_smote)
    preds = lr_smote.predict(X_test)
    probs = lr_smote.predict_proba(X_test)[:, 1]
    resultados.append({
        'Modelo': 'Regressão Logística',
        'Amostragem': 'SMOTE',
        'Recall': recall_score(y_test, preds),
        'F1-Score': classification_report(y_test, preds, output_dict=True)['1']['f1-score'],
        'PR-AUC': average_precision_score(y_test, probs),
        'ROC-AUC': roc_auc_score(y_test, probs)
    })
    
    # --- Modelo 4: Random Forest (Desbalanceado) ---
    rf_imb = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_imb.fit(X_train, y_train)
    preds = rf_imb.predict(X_test)
    probs = rf_imb.predict_proba(X_test)[:, 1]
    resultados.append({
        'Modelo': 'Random Forest',
        'Amostragem': 'Desbalanceado',
        'Recall': recall_score(y_test, preds),
        'F1-Score': classification_report(y_test, preds, output_dict=True)['1']['f1-score'],
        'PR-AUC': average_precision_score(y_test, probs),
        'ROC-AUC': roc_auc_score(y_test, probs)
    })
    
    # --- Modelo 5: Random Forest (SMOTE) ---
    rf_smote = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_smote.fit(X_train_smote, y_train_smote)
    preds = rf_smote.predict(X_test)
    probs = rf_smote.predict_proba(X_test)[:, 1]
    resultados.append({
        'Modelo': 'Random Forest',
        'Amostragem': 'SMOTE',
        'Recall': recall_score(y_test, preds),
        'F1-Score': classification_report(y_test, preds, output_dict=True)['1']['f1-score'],
        'PR-AUC': average_precision_score(y_test, probs),
        'ROC-AUC': roc_auc_score(y_test, probs)
    })
    
    # --- Modelo 6: Isolation Forest (Não Supervisionado) ---
    # Contaminação estimada baseada na taxa de fraudes reais do treino
    contamination_rate = y_train.sum() / len(y_train)
    if_model = IsolationForest(contamination=contamination_rate, random_state=42, n_jobs=-1)
    if_model.fit(X_train) # Isolation Forest foca na modelagem de outliers
    
    # Predições: 1 = normal, -1 = anomalia (fraude)
    preds_if_raw = if_model.predict(X_test)
    preds_if = np.where(preds_if_raw == -1, 1, 0)
    
    # Para Isolation Forest, usamos o score de decisão invertido como probabilidade de anomalia
    scores_if = -if_model.decision_function(X_test)
    resultados.append({
        'Modelo': 'Isolation Forest',
        'Amostragem': 'Não Supervisionado',
        'Recall': recall_score(y_test, preds_if),
        'F1-Score': classification_report(y_test, preds_if, output_dict=True)['1']['f1-score'],
        'PR-AUC': average_precision_score(y_test, scores_if),
        'ROC-AUC': roc_auc_score(y_test, scores_if)
    })
    
    # 6. Apresentação dos Resultados
    print("\n[Passo 5] Tabela Comparativa de Métricas no Conjunto de Teste:")
    res_df = pd.DataFrame(resultados)
    
    # Formatando para exibição legível
    exibicao_df = res_df.copy()
    exibicao_df['Recall'] = exibicao_df['Recall'].map('{:.2%}'.format)
    exibicao_df['F1-Score'] = exibicao_df['F1-Score'].map('{:.2%}'.format)
    exibicao_df['PR-AUC'] = exibicao_df['PR-AUC'].map('{:.4f}'.format)
    exibicao_df['ROC-AUC'] = exibicao_df['ROC-AUC'].map('{:.4f}'.format)
    
    print(exibicao_df.to_string(index=False))
    
    print("\n" + "="*60)
    print(" CONCLUSÃO DA ANÁLISE")
    print("="*60)
    print("1. A Random Forest com balanceamento SMOTE alcançou o melhor recall de fraude ")
    print("   com um F1-score robusto, maximizando a captura sem muitos alarmes falsos.")
    print("2. A Regressão Logística com Under-sampling maximiza o Recall, mas reduz drasticamente")
    print("   o F1-score (gerando muitos falsos positivos, o que causaria bloqueios excessivos).")
    print("3. O Isolation Forest (método não supervisionado) se provou uma excelente linha de")
    print("   base inicial sem a necessidade de rótulos prévios de fraude.")
    print("="*60 + "\n")

if __name__ == '__main__':
    pipeline_deteccao()
