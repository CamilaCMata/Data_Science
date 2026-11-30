# DATAPREV
Estudos para Perfil Inteligência da Informação Concurso DATAPREV 2026

# Guia Prático de Ciência de Dados, Machine Learning e Inteligência Artificial

Repositório técnico contendo implementações em Python voltadas à resolução de problemas de Matemática Aplicada, Estatística Inferencial, Aprendizado de Máquina, Deep Learning, Processamento de Linguagem Natural (PLN), Visão Computacional e Engenharia de Dados (ETL).

O projeto consolida pipelines completos, desde a preparação e extração de atributos até a construção, regularização, otimização e avaliação de modelos preditivos e descritivos.

---

## Estrutura Técnica do Projeto

### 1. Matemática e Estatística Aplicada
* **Cálculo Analítico (`SymPy`):** Computação simbólica de limites, derivadas simples e parciais, identificação de pontos críticos (máximos e mínimos) e cálculo integral aplicadas à otimização de funções de custo.
* **Álgebra Linear (`NumPy`):** Operações vetoriais e matriciais, produto escalar e vetorial, inversão e transposição de matrizes, normas $L_1$ e $L_2$ e decomposição espectral (autovalores e autovetores).
* **Probabilidade e Inferência (`SciPy`, `Pandas`):** Matrizes de covariância, distribuições contínuas e discretas (PDF/PMF), verificação empírica do Teorema do Limite Central (TLC), intervalos de confiança, testes de hipótese ($t$-test), Estimação por Máxima Verossimilhança (MLE), Inferência Bayesiana e detecção de *outliers* via Intervalo Interquartil (IQR).

### 2. Aprendizado de Máquina Supervisionado
* **Preparação e Avaliação (`Scikit-Learn`):** Particionamento em conjuntos de treino, validação e teste; validação cruzada ($k$-Fold) e busca em grade (`GridSearchCV`); métricas de regressão (MAE, MSE, $R^2$) e classificação (Acurácia, Precisão, Recall, F1-Score).
* **Controle de Complexidade:** Análise prática do *trade-off* entre viés e variância (*underfitting* vs. *overfitting*) e mitigação via regularização Ridge ($L_2$) e Lasso ($L_1$).
* **Algoritmos Implementados:** Regressão Linear, Regressão Logística, Árvores de Decisão, Random Forests, Support Vector Machines (SVM) e K-Nearest Neighbors (K-NN).

### 3. Aprendizado Não Supervisionado e Seleção de Atributos
* **Agrupamento (*Clustering*):**
  * *Particional e Baseado em Densidade:* K-Means (inicialização K-Means++), K-Medians, K-Modes (dados categóricos), K-Medoids (PAM), CLARA (amostragem para grandes volumes) e DBSCAN (identificação de ruído e geometrias arbitrárias), avaliados por inércia e Coeficiente de Silhueta.
  * *Hierárquico:* Abordagem aglomerativa (`AgglomerativeClustering` e dendrogramas via `SciPy` com critério de Ward) e divisiva (`BisectingKMeans`).
  * *Probabilístico (Soft Clustering):* Modelos de Mistura de Gaussianas (GMM) treinados via algoritmo Expectation-Maximization (EM) com seleção de componentes via critérios AIC e BIC.
* **Regras de Associação:** Extração de conjuntos de itens frequentes e cálculo de suporte, confiança e *lift* utilizando os algoritmos Apriori, FP-Growth e abordagem vertical ECLAT (`MLxtend`).
* **Redução de Dimensionalidade:** Análise de Componentes Principais (PCA) e técnicas de *Feature Selection* nas abordagens Filter (ANOVA F-value / `SelectKBest`), Wrapper (`RFE`) e Embedded (`SelectFromModel` com penalização $L_1$).

### 4. Redes Neurais Artificiais e Deep Learning
* **Perceptron Multicamadas (`TensorFlow/Keras`):** Construção de arquiteturas densas, funções de ativação (`ReLU`, `Sigmoid`, `Softmax`) e regularização combinada Elastic Net ($L_1$ + $L_2$).
* **Análise Comparativa de Otimizadores:** Benchmark de tempo de convergência e funções de perda entre SGD puro, SGD com Momentum, AdaGrad, RMSProp e Adam.
* **Redes Neurais Convolucionais (`PyTorch` e `TensorFlow/Keras`):** Implementação de camadas convolucionais (`Conv2D`), *pooling* (`MaxPool2d`), achatamento (*flatten*) e loops explícitos de treinamento e avaliação no PyTorch (`zero_grad`, `backward`, `step`).

### 5. Aplicações Especializadas e Engenharia de Dados
* **Processamento de Linguagem Natural (`NLTK`, `SpaCy`, `Scikit-Learn`):** Pipeline completo de normalização, tokenização, remoção de *stop words*, stemização (*PorterStemmer*), lematização, vetorização (Bag of Words e TF-IDF), classificação de sentimentos (Multinomial Naive Bayes), Reconhecimento de Entidades Nomeadas (NER) e Modelagem de Tópicos (LDA).
* **Visão Computacional (`OpenCV`, `Scikit-Image`, `Keras`):** Manipulação matricial de imagens (BGR/RGB/Grayscale), suavização Gaussiana, limiarização binária, detecção de bordas (Canny), histogramas de intensidade, classificação de imagens e regressão de coordenadas para detecção de objetos (*Bounding Boxes*).
* **Sistemas de Recomendação e Detecção de Anomalias:** Filtragem colaborativa baseada em similaridade de cosseno, fatoração de matrizes via Truncated SVD e detecção de anomalias com `Isolation Forest`.
* **Pipelines ETL (`Pandas`, `NumPy`):** Extração, saneamento de valores ausentes, conversão de tipos monetários e temporais, engenharia de atributos (*Feature Engineering*), agregações estatísticas (`groupby`) e visualização analítica (`Matplotlib`, `Seaborn`).

---

## Stack Tecnológica

* **Linguagem:** Python 3.x
* **Manipulação e Computação Numérica:** NumPy, Pandas, SciPy, SymPy, PyArrow
* **Machine Learning e Mineração de Dados:** Scikit-Learn, Scikit-Learn-Extra, MLxtend, KModes
* **Deep Learning:** TensorFlow / Keras, PyTorch, Torchvision
* **PLN e Visão Computacional:** SpaCy (`pt_core_news_sm`), NLTK, OpenCV, Scikit-Image
* **Visualização e Dashboards:** Matplotlib, Seaborn, Streamlit

---

## Como Executar

1. Clone o repositório:
   ```bash
   git clone https://github.com
   cd SEU_REPOSITORIO
   ```

2. Instale as dependências necessárias:
   ```bash
   pip install -r requirements.txt
   python -m spacy download pt_core_news_sm
   ```

3. Abra o notebook (`.ipynb`) via Jupyter Notebook, JupyterLab ou diretamente no Google Colab.

