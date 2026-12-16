
<div align="justify">

# Transformer na Análise de Risco de Crédito

## 1. Introdução

<p align="justify">A avaliação de risco de crédito é um problema importante para instituições financeiras, pois envolve identificar clientes com maior probabilidade de inadimplência a partir de características cadastrais e financeiras. Modelos tradicionais de Machine Learning conseguem explorar relações entre variáveis estruturadas, mas diferentes representações dos mesmos dados podem oferecer outras formas de identificar padrões relevantes.</p>

<p align="justify">Este projeto investiga se a incorporação de representações textuais pode melhorar a capacidade preditiva de um modelo XGBoost aplicado à classificação de risco de crédito. Para isso, utiliza-se a base real German Credit Risk, disponibilizada pela University of California Irvine (UCI), e são construídas representações textuais artificiais a partir de algumas características dos clientes.</p>

<p align="justify">A ideia de representar comportamento financeiro como texto se aproxima da proposta do nuFormer, modelo desenvolvido pelo Nubank para modelar hábitos financeiros. Em vez de analisar cada transação de forma isolada, o nuFormer utiliza a arquitetura Transformer para ler a sequência de gastos do cliente como se fosse uma frase, transformando seu histórico em uma representação rica que pode ser reutilizada em tarefas como crédito, fraude e personalização. O trabalho foi apresentado no artigo <i>“Your Spending Needs Attention: Modeling Financial Habits with Transformers”</i>.</p>

<p align="justify">A comparação considera três configurações: um modelo XGBoost utilizando exclusivamente as variáveis originais, um modelo XGBoost combinado com TF-IDF e outro combinado com embeddings produzidos por um Sentence Transformer. A avaliação utiliza uma separação por safras artificiais, curvas ROC, estabilidade do KS e acurácia das decisões com um limiar de risco definido em 35%.</p>

<p align="justify">O objetivo é verificar se as representações textuais acrescentam capacidade discriminativa ao modelo tradicional e avaliar as diferenças de desempenho entre as três abordagens.</p>

## 2. Objetivo

<p align="justify">O objetivo principal é comparar o desempenho de três modelos de classificação de risco de crédito:</p>

<p align="justify">1. <strong>Baseline:</strong> XGBoost treinado exclusivamente com as 24 variáveis numéricas originais da base German Credit.</p>

<p align="justify">2. <strong>XGBoost + TF-IDF:</strong> XGBoost treinado com as variáveis originais combinadas com a representação textual TF-IDF.</p>

<p align="justify">3. <strong>XGBoost + Transformer:</strong> XGBoost treinado com as variáveis originais combinadas com embeddings gerados pelo modelo Sentence Transformer.</p>

<p align="justify">A análise procura verificar se a representação textual melhora a classificação, observar a estabilidade da separação entre bons e maus pagadores por safra e comparar as decisões dos modelos utilizando o mesmo limiar de risco.</p>

## 3. Base de Dados e Preparação

### 3.1. German Credit Risk

<p align="justify">O experimento utiliza a base real German Credit Risk, carregada diretamente do repositório UCI.</p>

<p align="justify">A base possui 1.000 registros e 24 variáveis numéricas, além da variável de classificação. O processamento inicial ajusta a codificação do alvo para facilitar a interpretação dos resultados:</p>

| Valor original | Novo valor | Interpretação         |
| -------------- | ---------: | --------------------- |
| 1              |          0 | Bom pagador           |
| 2              |          1 | Mau pagador / Default |

<p align="justify">Dessa forma, a classe positiva (<code>1</code>) representa o cliente classificado como mau pagador, enquanto a classe negativa (<code>0</code>) representa o bom pagador.</p>

### 3.2. Criação das Safras Artificiais

<p align="justify">Como a base original não apresenta uma estrutura temporal de safras mensais, o notebook cria grupos artificiais utilizando a variável <code>feat_1</code>, correspondente à duração do crédito em meses.</p>

<p align="justify">A função <code>pd.qcut()</code> divide os registros em até 12 grupos ordenados por quantis:</p>

```python
df_raw["safra"] = (
    pd.qcut(
        df_raw["feat_1"],
        q=12,
        labels=False,
        duplicates="drop"
    ) + 1
)
```

<p align="justify">Essa estratégia permite avaliar os modelos em diferentes faixas da variável de duração do crédito.</p>

<p align="justify">É importante destacar que essas safras são artificiais: elas não representam meses reais de concessão de crédito nem uma evolução cronológica dos clientes. A ordenação é determinada pela duração do financiamento.</p>

### 3.3. Construção da Representação Textual

<p align="justify">O notebook transforma três características da base original em descrições textuais simplificadas.</p>

<p align="justify">A função <code>gerar_frase_cliente()</code> utiliza:</p>

- `feat_12`: classificação do segmento etário em jovem, adulto ou sênior.
- `feat_2`: classificação do histórico de pagamento em bom pagador, médio pagador ou alto risco.
- `feat_18`: classificação da situação profissional em autônomo, empregado ou desempregado.

<p align="justify">A representação resultante segue o padrão:</p>

```text
cliente_{segmento} historico_{historico} emprego_{emprego}
```

<p align="justify">Exemplo ilustrativo:</p>

```text
cliente_adulto historico_bom_pagador emprego_empregado
```

<p align="justify">Essa transformação converte informações estruturadas em uma sequência textual que pode ser processada por técnicas de representação de linguagem.</p>

<p align="justify">A representação textual não corresponde a uma descrição fornecida diretamente pelo cliente. Ela é construída artificialmente a partir de características existentes na base.</p>

## 4. Estratégia de Treinamento e Teste

<p align="justify">A separação dos dados é realizada com base nas safras artificiais:</p>

| Conjunto    | Safras | Finalidade              |
| ----------- | ------ | ----------------------- |
| Treinamento | 1 a 8  | Ajuste dos modelos      |
| Teste       | 9 a 12 | Avaliação de desempenho |

<p align="justify">O particionamento é implementado da seguinte maneira:</p>

```python
train_mask = df["safra"] <= 8
test_mask = df["safra"] >= 9

df_train = df[train_mask].reset_index(drop=True)
df_test = df[test_mask].reset_index(drop=True)
```

<p align="justify">As variáveis originais são mantidas separadamente das representações textuais para permitir a construção dos três conjuntos de treinamento.</p>

<p align="justify">O conjunto de teste contém <strong>87 registros</strong>, conforme a execução apresentada no notebook.</p>

<p align="justify">Essa estratégia representa uma avaliação por faixas de duração do crédito. Portanto, não deve ser interpretada como validação temporal tradicional, pois não existe uma sequência histórica real de concessões.</p>

## 5. Representação dos Dados

### 5.1. Modelo Baseline

<p align="justify">O primeiro modelo utiliza exclusivamente as 24 variáveis numéricas originais da base German Credit.</p>

<p align="justify">Essa configuração estabelece a referência para avaliar se as representações textuais acrescentam alguma capacidade preditiva.</p>

### 5.2. TF-IDF

<p align="justify">O segundo modelo combina as variáveis originais com uma representação textual gerada pelo <code>TfidfVectorizer</code>.</p>

<p align="justify">A configuração utilizada é:</p>

```python
vectorizer = TfidfVectorizer(max_features=50)
```

<p align="justify">O TF-IDF transforma os termos presentes nas descrições dos clientes em valores numéricos, considerando sua frequência e relevância dentro dos documentos.</p>

<p align="justify">O limite de 50 características controla a dimensão da representação textual.</p>

<p align="justify">As variáveis TF-IDF são concatenadas às variáveis originais antes do treinamento do XGBoost.</p>

### 5.3. Sentence Transformer

<p align="justify">O terceiro modelo utiliza o Sentence Transformer <code>all-MiniLM-L6-v2</code> para gerar embeddings das descrições textuais.</p>

```python
encoder = SentenceTransformer("all-MiniLM-L6-v2")

emb_train = encoder.encode(
    df_train["frase"].tolist(),
    show_progress_bar=False
)

emb_test = encoder.encode(
    df_test["frase"].tolist(),
    show_progress_bar=False
)
```

<p align="justify">Os embeddings representam cada descrição textual por um vetor numérico de 384 dimensões.</p>

<p align="justify">Esses vetores são concatenados às 24 variáveis originais da base, formando a entrada do terceiro modelo XGBoost.</p>

<p align="justify">A proposta é avaliar se uma representação semântica produzida por um modelo Transformer consegue oferecer informações úteis para a classificação de risco.</p>

## 6. Arquitetura dos Modelos

<p align="justify">Os três modelos utilizam o algoritmo XGBoost, com a mesma configuração básica:</p>

```python
XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)
```

<p align="justify">A comparação mantém o algoritmo de classificação e altera a representação dos dados fornecidos ao treinamento.</p>

| Modelo                | Variáveis originais | Representação textual       |
| --------------------- | ------------------: | --------------------------- |
| Baseline              |                  24 | Nenhuma                     |
| XGBoost + TF-IDF      |                  24 | TF-IDF                      |
| XGBoost + Transformer |                  24 | Embeddings de 384 dimensões |

<p align="justify">A estrutura permite avaliar o impacto da inclusão de representações textuais sem substituir o algoritmo principal de classificação.</p>

## 7. Análise dos Resultados

### 7.1. Estabilidade do KS por Safra

<p align="justify">A primeira análise compara a estatística KS dos três modelos nas safras de teste.</p>

<p align="justify">Para cada safra, o notebook separa os clientes classificados como bons e maus pagadores e calcula a estatística de duas amostras utilizando <code>ks_2samp()</code>.</p>

<p align="justify">O objetivo é observar a capacidade de separação entre as duas classes em cada grupo de duração do crédito.</p>

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig1.png" alt="Estabilidade do KS por Safra">
</p>

<p align="center">
  Figura 1 — Estabilidade do KS por Safra
</p>

<p align="justify">A análise da figura permite comparar a discriminação dos modelos nas diferentes safras artificiais. Uma curva com valores mais elevados indica maior separação entre as distribuições dos scores de bons e maus pagadores naquele grupo.</p>

<p align="justify">A estabilidade entre as safras também é relevante: diferenças expressivas entre os grupos podem indicar que o desempenho do modelo varia conforme a faixa de duração do crédito.</p>

<p align="justify">É importante observar que o KS apresentado nessa figura é calculado separadamente dentro de cada safra, não sendo diretamente equivalente a uma única estatística KS global do conjunto de teste.</p>

### 7.2. Curva ROC Comparativa

<p align="justify">A segunda análise utiliza a curva ROC para comparar a capacidade dos modelos de distinguir bons e maus pagadores no conjunto de teste.</p>

<p align="justify">A curva ROC relaciona a taxa de verdadeiros positivos (TPR) com a taxa de falsos positivos (FPR), considerando diferentes limiares de classificação.</p>

<p align="justify">A área sob a curva, denominada AUC, resume a capacidade discriminativa de cada modelo.</p>

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig2.png" alt="Curva ROC Comparativa">
</p>

<p align="center">
  Figura 2 — Curva ROC Comparativa
</p>

<p align="justify">A comparação das curvas permite identificar qual configuração apresenta melhor capacidade de ordenação dos clientes conforme o risco estimado.</p>

<p align="justify">Uma curva mais próxima do canto superior esquerdo indica melhor discriminação. Entretanto, a AUC deve ser interpretada em conjunto com outras métricas, pois não representa diretamente a acurácia das decisões em um limiar específico.</p>

### 7.3. Importância das Variáveis

<p align="justify">A terceira análise apresenta as dez variáveis mais importantes do modelo XGBoost treinado com os embeddings do Transformer.</p>

<p align="justify">O notebook utiliza os valores de <code>feature_importances_</code> do modelo e seleciona as dez maiores importâncias.</p>

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig3.png" alt="Importância das Variáveis do Modelo Transformer">
</p>

<p align="center">
  Figura 3 — Importância das Variáveis do Modelo Transformer
</p>

<p align="justify">A figura permite observar quais variáveis receberam maior importância durante o treinamento do modelo combinado.</p>

<p align="justify">Como a entrada contém tanto as variáveis originais quanto os 384 componentes dos embeddings, a análise pode indicar se o modelo utiliza principalmente informações estruturadas ou dimensões da representação textual.</p>

<p align="justify">É importante destacar que os componentes dos embeddings não possuem interpretação direta como as variáveis originais. Uma dimensão isolada não representa necessariamente uma característica específica do cliente.</p>

## 8. Avaliação das Decisões com Limiar de 35%

<p align="justify">Além das curvas ROC e da análise do KS, o notebook realiza uma avaliação das decisões dos modelos utilizando um limiar de risco de 35%.</p>

```python
threshold = 0.35

df_analise["decisao_baseline"] = (
    df_analise["score_baseline"] > threshold
).astype(int)

df_analise["decisao_tfidf"] = (
    df_analise["score_tfidf"] > threshold
).astype(int)

df_analise["decisao_transformer"] = (
    df_analise["score_transformer"] > threshold
).astype(int)
```

<p align="justify">A regra considera:</p>

- Score superior a 35%: classificação como mau pagador.
- Score igual ou inferior a 35%: classificação como bom pagador.

<p align="justify">Com esse limiar, o notebook calcula a proporção de classificações corretas de cada modelo e identifica os registros em que as decisões divergem.</p>

### 8.1. Comparação da Taxa de Acerto

<p align="justify">Os resultados apresentados na execução foram:</p>

| Métrica              | Baseline | TF-IDF | Transformer |
| -------------------- | -------: | -----: | ----------: |
| Quantidade de testes |       87 |     87 |          87 |
| Taxa de acerto       |    62,1% |  64,4% |       65,5% |

<p align="justify">O modelo Baseline apresenta uma taxa de acerto de 62,1%. A inclusão da representação TF-IDF eleva o resultado para 64,4%, enquanto o modelo com Transformer alcança 65,5%.</p>

<p align="justify">Nesse critério, o Transformer apresenta o melhor resultado entre as três configurações.</p>

<p align="justify">A diferença entre o Transformer e o Baseline é de 3,4 pontos percentuais. Em relação ao TF-IDF, a diferença é de 1,1 ponto percentual.</p>

<p align="justify">Esses resultados indicam uma melhora na taxa de acerto com a inclusão das representações textuais, embora a diferença entre TF-IDF e Transformer seja relativamente pequena.</p>

### 8.2. Divergência entre as Decisões

<p align="justify">O notebook também identifica os registros em que pelo menos um dos modelos apresenta uma decisão diferente dos demais.</p>

<p align="justify">O resultado apresentado foi:</p>

```text
SOMA TOTAL DE CASOS COM DIVERGÊNCIA DE DECISÃO: 15
```

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig4.png" alt="Taxa de Acerto nas Divergências">
</p>

<p align="justify">Portanto, dos 87 registros avaliados, 15 apresentam alguma divergência entre as classificações produzidas pelos três modelos.</p>
<p align="justify">O modelo Transformer apresentou o melhor resultado com 53.3% de acerto nas divergencias</p>

<p align="justify">Esse resultado demonstra que as diferentes representações dos dados podem alterar a decisão final de classificação, mesmo quando os modelos utilizam o mesmo algoritmo de aprendizado.</p>

<p align="justify">A divergência não significa necessariamente que um modelo esteja correto e os demais incorretos. Ela indica que os modelos produzem decisões diferentes, cuja qualidade deve ser avaliada em relação aos rótulos reais.</p>

## 9. Discussão dos Resultados

<p align="justify">Os resultados mostram uma evolução progressiva da taxa de acerto conforme são adicionadas representações textuais aos dados originais.</p>

<p align="justify">O modelo Baseline estabelece a referência com 62,1% de acurácia. A inclusão do TF-IDF melhora o resultado para 64,4%, enquanto o uso dos embeddings do Sentence Transformer alcança 65,5%.</p>

<p align="justify">Essa evolução sugere que a transformação de características estruturadas em representações textuais pode oferecer informações úteis ao processo de classificação.</p>

<p align="justify">Entretanto, existe uma particularidade metodológica importante: as descrições textuais são construídas a partir de três variáveis que já fazem parte das informações originais da base. Portanto, TF-IDF e Transformer não recebem informações independentes ou novas sobre os clientes. Eles recebem outras representações de características que já estão disponíveis ao modelo Baseline.</p>

<p align="justify">Assim, o ganho observado deve ser interpretado como resultado da mudança na representação dos dados, e não como evidência de que o modelo passou a utilizar informações adicionais sobre os clientes.</p>

<p align="justify">Outro ponto importante é que o conjunto de teste contém somente 87 registros. Embora o Transformer tenha apresentado a maior taxa de acerto, a diferença de desempenho precisa ser avaliada com cautela, pois uma quantidade limitada de observações pode tornar os resultados sensíveis a poucos erros de classificação.</p>

<p align="justify">Além disso, a divisão por safras utiliza quantis da duração do crédito, e não períodos históricos reais. Por isso, a estabilidade observada entre as safras não demonstra, isoladamente, a capacidade de generalização do modelo para novos períodos de concessão.</p>

## 10. Limitações e Próximas Etapas

<p align="justify">O experimento apresenta algumas limitações que devem ser consideradas antes de qualquer aplicação em produção:</p>

<p align="justify">1. <strong>Safras artificiais:</strong> os grupos são construídos a partir da duração do crédito e não representam períodos cronológicos reais.</p>

<p align="justify">2. <strong>Representação textual derivada:</strong> as frases são geradas a partir de três variáveis que já estão presentes na base original.</p>

<p align="justify">3. <strong>Tamanho do conjunto de teste:</strong> os 87 registros limitam a robustez das conclusões estatísticas.</p>

<p align="justify">4. <strong>Limiar fixo:</strong> o valor de 35% é utilizado para comparar as decisões, mas não foi demonstrado que seja o limiar economicamente ideal.</p>

<p align="justify">5. <strong>Interpretação dos embeddings:</strong> as dimensões produzidas pelo Transformer não possuem interpretação direta, exigindo técnicas adicionais de explicabilidade.</p>

<p align="justify">6. <strong>Ausência de validação temporal real:</strong> a estratégia atual não permite concluir como os modelos se comportariam diante de mudanças históricas no perfil dos clientes.</p>

<p align="justify">Como próximas etapas, recomenda-se:</p>

- Realizar validação cruzada estratificada e avaliar a variabilidade das métricas.
- Investigar outros limiares de classificação e seus impactos sobre falsos positivos e falsos negativos.
- Avaliar métricas adicionais, como precisão, recall, F1-score e matriz de confusão.
- Comparar a importância das variáveis originais com a dos componentes dos embeddings.
- Testar representações textuais mais ricas, incorporando informações que não sejam apenas transformações das variáveis existentes.
- Construir uma estratégia de validação temporal com dados que possuam datas reais de concessão de crédito.
- Avaliar a estabilidade do desempenho em bases externas.

## 11. Conclusão

<p align="justify">O experimento comparou três configurações de XGBoost aplicadas à classificação de risco de crédito utilizando a base real German Credit Risk: variáveis numéricas originais, variáveis originais combinadas com TF-IDF e variáveis originais combinadas com embeddings de um Sentence Transformer.</p>

<p align="justify">Na avaliação com limiar de 35%, o modelo Baseline alcançou 62,1% de acurácia, o modelo TF-IDF obteve 64,4% e o modelo Transformer atingiu 65,5%.</p>

<p align="justify">Portanto, entre as três configurações avaliadas, o XGBoost combinado com Transformer apresentou a maior taxa de acerto. O modelo também apresentou uma diferença positiva em relação ao Baseline, embora a vantagem sobre o TF-IDF tenha sido pequena.</p>

<p align="justify">O experimento demonstra que a representação dos dados pode influenciar o desempenho de modelos tradicionais de Machine Learning. Entretanto, os resultados ainda não permitem afirmar que Transformers sejam universalmente superiores ao TF-IDF ou que a arquitetura esteja pronta para aplicação em produção.</p>

<p align="justify">Para sustentar essa conclusão, são necessárias avaliações adicionais com validação mais robusta, safras temporais reais, análise de incerteza e testes em bases independentes.</p>

</div>

```
