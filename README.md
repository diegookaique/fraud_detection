# 🔍 Detecção de Fraude em Cartão de Crédito
### Machine Learning aplicado à identificação de transações fraudulentas em tempo real

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Otimizado-red?logo=xgboost)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-purple)
![Status](https://img.shields.io/badge/Status-Concluído-brightgreen)

---

## 📌 Sobre o Projeto

Projeto completo de **Data Science** para detecção de fraudes em transações de cartão de crédito. O maior desafio do problema é o severo **desbalanceamento de classes** — apenas **0,17%** das transações são fraudes (492 em 284.807).

Um modelo ingênuo que classifica tudo como legítimo atingiria 99,8% de acurácia e seria completamente inútil. Por isso, o projeto adota métricas robustas ao desbalanceamento (**AUC-PR** e **Recall-Fraude**) e técnicas específicas como **SMOTE** e **ajuste de threshold**.

---

## 📊 Resultados Finais

| Modelo | AUC-ROC | AUC-PR | Recall-Fraude | F1-Fraude |
|--------|---------|--------|---------------|-----------|
| Logistic Regression (Baseline) | 0.9649 | 0.5926 | 0.8451 | 0.2007 |
| XGBoost (Default) | 0.9749 | 0.8122 | 0.7606 | 0.8182 |
| LightGBM (Default) | 0.9690 | 0.8079 | 0.7887 | 0.8235 |
| XGBoost (Otimizado) | **0.9795** | **0.8176** | 0.7606 | 0.8244 |
| LightGBM (Otimizado) | 0.9780 | 0.8162 | 0.7465 | **0.8346** |

### 🏆 Modelo Selecionado: **XGBoost Otimizado**
- **AUC-PR:** 0.8176 — ganho de **+38%** sobre o baseline (0.5926)
- **Threshold ajustado:** 0.76 — maximizando F1-Fraude na validação
- **Recall-Fraude com threshold 0.50:** 76,06%
- Exportado via `joblib` e pronto para integração em produção

---

## 🗂️ Estrutura do Projeto

```
fraud-detection/
│
├── fraud_detection.ipynb          # Notebook principal — pipeline completo
├── modelo_fraude_final.pkl        # Modelo exportado (XGBoost Otimizado)
├── scaler_fraude.pkl              # Scaler (RobustScaler) para novos dados
├── Base_M43_Pratique_CREDIT_CARD_FRAUD.csv  # Dataset
└── README.md
```

---

## 🔄 Pipeline Completo

```
1. Coleta de Dados
      ↓
2. Limpeza e Pré-processamento
   • Remoção de nulos e duplicatas
      ↓
3. Análise Exploratória (EDA)
   • Padrões temporais, distribuições, correlações
      ↓
4. Feature Engineering
   • 9 novas variáveis derivadas
      ↓
5. Preparação dos Dados
   • Split estratificado + RobustScaler + SMOTE
      ↓
6. Modelagem
   • 5 modelos + RandomizedSearchCV
      ↓
7. Avaliação e Seleção
   • Score composto ponderado
      ↓
8. Ajuste de Threshold + Exportação
```

---

## 🛠️ Feature Engineering — 9 Variáveis Criadas

### Temporais
| Feature | Descrição |
|---------|-----------|
| `hora_do_dia` | Hora extraída do campo Time (0–23) |
| `periodo_dia` | Madrugada / Manhã / Tarde / Noite |
| `is_madrugada` | Flag binária para transações entre 0h e 5h |

### Amount
| Feature | Descrição |
|---------|-----------|
| `Log_Amount` | Corrige a assimetria extrema da variável Amount |
| `is_amount_zero` | Flag para transações com valor zero |
| `is_amount_small` | Flag para valores abaixo de R$1 |

### Risco PCA
| Feature | Descrição |
|---------|-----------|
| `v_risk_score` | Combinação ponderada de V17, V14, V12, V10, V16, V3 |
| `high_risk_combo` | V17 e V14 simultaneamente abaixo do percentil 5 |
| `risk_x_amount` | Interação entre risco e valor da transação |

> 📌 `v_risk_score` alcançou correlação de **~0,60** com a variável fraude — a maior do dataset.

---

## 🔍 Principais Insights da EDA

- 🌙 **Madrugada (0h–5h):** taxa de fraude de **0,48%** — quase **3× a média geral** (0,17%)
- 📉 **V17 e V14** são as features PCA mais preditivas: correlação de **-0,33** e **-0,30** com fraude
- ⚠️ **high_risk_combo:** quando V17 e V14 estão simultaneamente no percentil 5, a taxa de fraude sobe para **~20%**
- 💰 **Log_Amount:** fraudes concentram-se em valores menores — fraudadores evitam transações altas para não acionar alertas manuais

---

## ⚙️ Tecnologias Utilizadas

| Categoria | Bibliotecas |
|-----------|-------------|
| Manipulação de dados | `pandas`, `numpy` |
| Visualização | `matplotlib`, `seaborn` |
| Pré-processamento | `scikit-learn` (RobustScaler, train_test_split) |
| Balanceamento | `imbalanced-learn` (SMOTE) |
| Modelos | `scikit-learn`, `xgboost`, `lightgbm` |
| Otimização | `RandomizedSearchCV`, `StratifiedKFold` |
| Métricas | `roc_auc_score`, `average_precision_score`, `f1_score` |
| Exportação | `joblib` |

---

## 🚀 Como Usar

### 1. Clone o repositório
```bash
git clone https://github.com/diegookaique/fraud-detection.git
cd fraud-detection
```

### 2. Instale as dependências
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm joblib scipy
```

### 3. Execute o notebook
```bash
jupyter notebook fraud_detection.ipynb
```

### 4. Usando o modelo em produção
```python
import joblib
import numpy as np

# Carregar modelo e scaler
modelo = joblib.load('modelo_fraude_final.pkl')
scaler = joblib.load('scaler_fraude.pkl')

# Pré-processar nova transação
cols_escalar = ['hora_do_dia', 'v_risk_score', 'risk_x_amount', 'Log_Amount']
X_novo[cols_escalar] = scaler.transform(X_novo[cols_escalar])

# Predição
prob = modelo.predict_proba(X_novo)[:, 1]
fraude = (prob >= 0.76).astype(int)  # threshold otimizado
```

---

## 📂 Sobre os Dados

- **Fonte:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Instituição:** Universidade Livre de Bruxelas (ULB)
- **Período:** Setembro de 2013 — 2 dias de transações europeias
- **Volume:** 284.807 transações | 492 fraudes (0,17%)
- **Variáveis:** 30 features — V1 a V28 anonimizadas via PCA, `Time`, `Amount` e `Class`

---

## 📈 Por que XGBoost venceu?

As features V1–V28 são componentes PCA que criam **fronteiras de decisão não-lineares**. A Regressão Logística, sendo linear, não consegue capturar essas relações. Modelos de **Gradient Boosting** navegam naturalmente por esses espaços através das árvores de decisão sequenciais.

Além disso, features como `risk_x_amount` e `high_risk_combo` dependem de **combinações de variáveis** — que o boosting captura em cada nó das árvores, gerando ganho expressivo sobre o baseline linear.

---

## 🔮 Próximos Passos

- [ ] **Análise SHAP** — explicabilidade individual de cada predição
- [ ] **Monitoramento de drift** — acompanhar mudanças nas distribuições de V1–V28 em produção
- [ ] **Retreinamento periódico** — incorporar novos padrões de fraude
- [ ] **API REST** — deploy do modelo via FastAPI ou Flask

---

## 👤 Autor

**Diego Kaique**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-diego--kaique-blue?logo=linkedin)](https://linkedin.com/in/diego-kaique-9ba3697b)
[![GitHub](https://img.shields.io/badge/GitHub-diegookaique-black?logo=github)](https://github.com/diegookaique)
[![Email](https://img.shields.io/badge/Email-kaique__0208%40hotmail.com-red?logo=gmail)](mailto:kaique_0208@hotmail.com)

---

> *"Dados não mentem — mas precisam ser bem perguntados."*
