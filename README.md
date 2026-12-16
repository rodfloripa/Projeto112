

# Transformer na Análise de Risco de Crédito

## 1. Introdução

A avaliação de risco de crédito é um problema importante para instituições financeiras, pois envolve identificar clientes com maior probabilidade de inadimplência a partir de características cadastrais e financeiras. Modelos tradicionais de Machine Learning conseguem explorar relações entre variáveis estruturadas, mas diferentes representações dos mesmos dados podem oferecer outras formas de identificar padrões relevantes.

Este projeto investiga se a incorporação de representações textuais pode melhorar a capacidade preditiva de um modelo XGBoost aplicado à classificação de risco de crédito. Para isso, utiliza-se a base real German Credit Risk, disponibilizada pela University of California Irvine (UCI), e são construídas representações textuais artificiais a partir de algumas características dos clientes.

A comparação considera três configurações: um modelo XGBoost utilizando exclusivamente as variáveis originais, um modelo XGBoost combinado com TF-IDF e outro combinado com embeddings produzidos por um Sentence Transformer. A avaliação utiliza uma separação por safras artificiais, curvas ROC, estabilidade do KS e acurácia das decisões com um limiar de risco definido em 35%.

O objetivo é verificar se as representações textuais acrescentam capacidade discriminativa ao modelo tradicional e avaliar as diferenças de desempenho entre as três abordagens.

## 2. Objetivo

O objetivo principal é comparar o desempenho de três modelos de classificação de risco de crédito:

1. **Baseline:** XGBoost treinado exclusivamente com as 24 variáveis numéricas originais da base German Credit.
2. **XGBoost + TF-IDF:** XGBoost treinado com as variáveis originais combinadas com a representação textual TF-IDF.
3. **XGBoost + Transformer:** XGBoost treinado com as variáveis originais combinadas com embeddings gerados pelo modelo Sentence Transformer.

A análise procura verificar se a representação textual melhora a classificação, observar a estabilidade da separação entre bons e maus pagadores por safra e comparar as decisões dos modelos utilizando o mesmo limiar de risco.

## 3. Base de Dados e Preparação

### 3.1. German Credit Risk

O experimento utiliza a base real German Credit Risk, carregada diretamente do repositório UCI.

A base possui 1.000 registros e 24 variáveis numéricas, além da variável de classificação. O processamento inicial ajusta a codificação do alvo para facilitar a interpretação dos resultados:

| Valor original | Novo valor | Interpretação         |
| -------------- | ---------: | --------------------- |
| 1              |          0 | Bom pagador           |
| 2              |          1 | Mau pagador / Default |

Dessa forma, a classe positiva (`1`) representa o cliente classificado como mau pagador, enquanto a classe negativa (`0`) representa o bom pagador.

### 3.2. Criação das Safras Artificiais

Como a base original não apresenta uma estrutura temporal de safras mensais, o notebook cria grupos artificiais utilizando a variável `feat_1`, correspondente à duração do crédito em meses.

A função `pd.qcut()` divide os registros em até 12 grupos ordenados por quantis:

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

Essa estratégia permite avaliar os modelos em diferentes faixas da variável de duração do crédito.

É importante destacar que essas safras são artificiais: elas não representam meses reais de concessão de crédito nem uma evolução cronológica dos clientes. A ordenação é determinada pela duração do financiamento.

### 3.3. Construção da Representação Textual

O notebook transforma três características da base original em descrições textuais simplificadas.

A função `gerar_frase_cliente()` utiliza:

- `feat_12`: classificação do segmento etário em jovem, adulto ou sênior.
- `feat_2`: classificação do histórico de pagamento em bom pagador, médio pagador ou alto risco.
- `feat_18`: classificação da situação profissional em autônomo, empregado ou desempregado.

A representação resultante segue o padrão:

```text
cliente_{segmento} historico_{historico} emprego_{emprego}
```

Exemplo ilustrativo:

```text
cliente_adulto historico_bom_pagador emprego_empregado
```

Essa transformação converte informações estruturadas em uma sequência textual que pode ser processada por técnicas de representação de linguagem.

A representação textual não corresponde a uma descrição fornecida diretamente pelo cliente. Ela é construída artificialmente a partir de características existentes na base.

## 4. Estratégia de Treinamento e Teste

A separação dos dados é realizada com base nas safras artificiais:

| Conjunto    | Safras | Finalidade              |
| ----------- | ------ | ----------------------- |
| Treinamento | 1 a 8  | Ajuste dos modelos      |
| Teste       | 9 a 12 | Avaliação de desempenho |

O particionamento é implementado da seguinte maneira:

```python
train_mask = df["safra"] <= 8
test_mask = df["safra"] >= 9

df_train = df[train_mask].reset_index(drop=True)
df_test = df[test_mask].reset_index(drop=True)
```

As variáveis originais são mantidas separadamente das representações textuais para permitir a construção dos três conjuntos de treinamento.

O conjunto de teste contém **87 registros**, conforme a execução apresentada no notebook.

Essa estratégia representa uma avaliação por faixas de duração do crédito. Portanto, não deve ser interpretada como validação temporal tradicional, pois não existe uma sequência histórica real de concessões.

## 5. Representação dos Dados

### 5.1. Modelo Baseline

O primeiro modelo utiliza exclusivamente as 24 variáveis numéricas originais da base German Credit.

Essa configuração estabelece a referência para avaliar se as representações textuais acrescentam alguma capacidade preditiva.

### 5.2. TF-IDF

O segundo modelo combina as variáveis originais com uma representação textual gerada pelo `TfidfVectorizer`.

A configuração utilizada é:

```python
vectorizer = TfidfVectorizer(max_features=50)
```

O TF-IDF transforma os termos presentes nas descrições dos clientes em valores numéricos, considerando sua frequência e relevância dentro dos documentos.

O limite de 50 características controla a dimensão da representação textual.

As variáveis TF-IDF são concatenadas às variáveis originais antes do treinamento do XGBoost.

### 5.3. Sentence Transformer

O terceiro modelo utiliza o Sentence Transformer `all-MiniLM-L6-v2` para gerar embeddings das descrições textuais.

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

Os embeddings representam cada descrição textual por um vetor numérico de 384 dimensões.

Esses vetores são concatenados às 24 variáveis originais da base, formando a entrada do terceiro modelo XGBoost.

A proposta é avaliar se uma representação semântica produzida por um modelo Transformer consegue oferecer informações úteis para a classificação de risco.

## 6. Arquitetura dos Modelos

Os três modelos utilizam o algoritmo XGBoost, com a mesma configuração básica:

```python
XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)
```

A comparação mantém o algoritmo de classificação e altera a representação dos dados fornecidos ao treinamento.

| Modelo                | Variáveis originais | Representação textual       |
| --------------------- | ------------------: | --------------------------- |
| Baseline              |                  24 | Nenhuma                     |
| XGBoost + TF-IDF      |                  24 | TF-IDF                      |
| XGBoost + Transformer |                  24 | Embeddings de 384 dimensões |

A estrutura permite avaliar o impacto da inclusão de representações textuais sem substituir o algoritmo principal de classificação.

## 7. Análise dos Resultados

### 7.1. Estabilidade do KS por Safra

A primeira análise compara a estatística KS dos três modelos nas safras de teste.

Para cada safra, o notebook separa os clientes classificados como bons e maus pagadores e calcula a estatística de duas amostras utilizando `ks_2samp()`.

O objetivo é observar a capacidade de separação entre as duas classes em cada grupo de duração do crédito.

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig1.png" alt="Estabilidade do KS por Safra">
</p>

<p align="center">
  Figura 1 — Estabilidade do KS por Safra
</p>

A análise da figura permite comparar a discriminação dos modelos nas diferentes safras artificiais. Uma curva com valores mais elevados indica maior separação entre as distribuições dos scores de bons e maus pagadores naquele grupo.

A estabilidade entre as safras também é relevante: diferenças expressivas entre os grupos podem indicar que o desempenho do modelo varia conforme a faixa de duração do crédito.

É importante observar que o KS apresentado nessa figura é calculado separadamente dentro de cada safra, não sendo diretamente equivalente a uma única estatística KS global do conjunto de teste.

### 7.2. Curva ROC Comparativa

A segunda análise utiliza a curva ROC para comparar a capacidade dos modelos de distinguir bons e maus pagadores no conjunto de teste.

A curva ROC relaciona a taxa de verdadeiros positivos (TPR) com a taxa de falsos positivos (FPR), considerando diferentes limiares de classificação.

A área sob a curva, denominada AUC, resume a capacidade discriminativa de cada modelo.

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig2.png" alt="Curva ROC Comparativa">
</p>

<p align="center">
  Figura 2 — Curva ROC Comparativa
</p>

A comparação das curvas permite identificar qual configuração apresenta melhor capacidade de ordenação dos clientes conforme o risco estimado.

Uma curva mais próxima do canto superior esquerdo indica melhor discriminação. Entretanto, a AUC deve ser interpretada em conjunto com outras métricas, pois não representa diretamente a acurácia das decisões em um limiar específico.

### 7.3. Importância das Variáveis

A terceira análise apresenta as dez variáveis mais importantes do modelo XGBoost treinado com os embeddings do Transformer.

O notebook utiliza os valores de `feature_importances_` do modelo e seleciona as dez maiores importâncias.

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig3.png" alt="Importância das Variáveis do Modelo Transformer">
</p>

<p align="center">
  Figura 3 — Importância das Variáveis do Modelo Transformer
</p>

A figura permite observar quais variáveis receberam maior importância durante o treinamento do modelo combinado.

Como a entrada contém tanto as variáveis originais quanto os 384 componentes dos embeddings, a análise pode indicar se o modelo utiliza principalmente informações estruturadas ou dimensões da representação textual.

É importante destacar que os componentes dos embeddings não possuem interpretação direta como as variáveis originais. Uma dimensão isolada não representa necessariamente uma característica específica do cliente.

## 8. Avaliação das Decisões com Limiar de 35%

Além das curvas ROC e da análise do KS, o notebook realiza uma avaliação das decisões dos modelos utilizando um limiar de risco de 35%.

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

A regra considera:

- Score superior a 35%: classificação como mau pagador.
- Score igual ou inferior a 35%: classificação como bom pagador.

Com esse limiar, o notebook calcula a proporção de classificações corretas de cada modelo e identifica os registros em que as decisões divergem.

### 8.1. Comparação da Taxa de Acerto

Os resultados apresentados na execução foram:

| Métrica              | Baseline | TF-IDF | Transformer |
| -------------------- | -------: | -----: | ----------: |
| Quantidade de testes |       87 |     87 |          87 |
| Taxa de acerto       |    62,1% |  64,4% |       65,5% |

O modelo Baseline apresenta uma taxa de acerto de 62,1%. A inclusão da representação TF-IDF eleva o resultado para 64,4%, enquanto o modelo com Transformer alcança 65,5%.

Nesse critério, o Transformer apresenta o melhor resultado entre as três configurações.

A diferença entre o Transformer e o Baseline é de 3,4 pontos percentuais. Em relação ao TF-IDF, a diferença é de 1,1 ponto percentual.

Esses resultados indicam uma melhora na taxa de acerto com a inclusão das representações textuais, embora a diferença entre TF-IDF e Transformer seja relativamente pequena.

### 8.2. Divergência entre as Decisões

O notebook também identifica os registros em que pelo menos um dos modelos apresenta uma decisão diferente dos demais.

O resultado apresentado foi:

```text
SOMA TOTAL DE CASOS COM DIVERGÊNCIA DE DECISÃO: 15
```
<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig4.png" alt="Taxa de Acerto nas Divergências">
</p>

Portanto, dos 87 registros avaliados, 15 apresentam alguma divergência entre as classificações produzidas pelos três modelos.
O modelo Transformer apresentou o melhor resultado com 53.3% de acerto nas divergencias

Esse resultado demonstra que as diferentes representações dos dados podem alterar a decisão final de classificação, mesmo quando os modelos utilizam o mesmo algoritmo de aprendizado.

A divergência não significa necessariamente que um modelo esteja correto e os demais incorretos. Ela indica que os modelos produzem decisões diferentes, cuja qualidade deve ser avaliada em relação aos rótulos reais.

## 9. Discussão dos Resultados

Os resultados mostram uma evolução progressiva da taxa de acerto conforme são adicionadas representações textuais aos dados originais.

O modelo Baseline estabelece a referência com 62,1% de acurácia. A inclusão do TF-IDF melhora o resultado para 64,4%, enquanto o uso dos embeddings do Sentence Transformer alcança 65,5%.

Essa evolução sugere que a transformação de características estruturadas em representações textuais pode oferecer informações úteis ao processo de classificação.

Entretanto, existe uma particularidade metodológica importante: as descrições textuais são construídas a partir de três variáveis que já fazem parte das informações originais da base. Portanto, TF-IDF e Transformer não recebem informações independentes ou novas sobre os clientes. Eles recebem outras representações de características que já estão disponíveis ao modelo Baseline.

Assim, o ganho observado deve ser interpretado como resultado da mudança na representação dos dados, e não como evidência de que o modelo passou a utilizar informações adicionais sobre os clientes.

Outro ponto importante é que o conjunto de teste contém somente 87 registros. Embora o Transformer tenha apresentado a maior taxa de acerto, a diferença de desempenho precisa ser avaliada com cautela, pois uma quantidade limitada de observações pode tornar os resultados sensíveis a poucos erros de classificação.

Além disso, a divisão por safras utiliza quantis da duração do crédito, e não períodos históricos reais. Por isso, a estabilidade observada entre as safras não demonstra, isoladamente, a capacidade de generalização do modelo para novos períodos de concessão.

## 10. Limitações e Próximas Etapas

O experimento apresenta algumas limitações que devem ser consideradas antes de qualquer aplicação em produção:

1. **Safras artificiais:** os grupos são construídos a partir da duração do crédito e não representam períodos cronológicos reais.
2. **Representação textual derivada:** as frases são geradas a partir de três variáveis que já estão presentes na base original.
3. **Tamanho do conjunto de teste:** os 87 registros limitam a robustez das conclusões estatísticas.
4. **Limiar fixo:** o valor de 35% é utilizado para comparar as decisões, mas não foi demonstrado que seja o limiar economicamente ideal.
5. **Interpretação dos embeddings:** as dimensões produzidas pelo Transformer não possuem interpretação direta, exigindo técnicas adicionais de explicabilidade.
6. **Ausência de validação temporal real:** a estratégia atual não permite concluir como os modelos se comportariam diante de mudanças históricas no perfil dos clientes.

Como próximas etapas, recomenda-se:

- Realizar validação cruzada estratificada e avaliar a variabilidade das métricas.
- Investigar outros limiares de classificação e seus impactos sobre falsos positivos e falsos negativos.
- Avaliar métricas adicionais, como precisão, recall, F1-score e matriz de confusão.
- Comparar a importância das variáveis originais com a dos componentes dos embeddings.
- Testar representações textuais mais ricas, incorporando informações que não sejam apenas transformações das variáveis existentes.
- Construir uma estratégia de validação temporal com dados que possuam datas reais de concessão de crédito.
- Avaliar a estabilidade do desempenho em bases externas.

## 11. Conclusão

O experimento comparou três configurações de XGBoost aplicadas à classificação de risco de crédito utilizando a base real German Credit Risk: variáveis numéricas originais, variáveis originais combinadas com TF-IDF e variáveis originais combinadas com embeddings de um Sentence Transformer.

Na avaliação com limiar de 35%, o modelo Baseline alcançou 62,1% de acurácia, o modelo TF-IDF obteve 64,4% e o modelo Transformer atingiu 65,5%.

Portanto, entre as três configurações avaliadas, o XGBoost combinado com Transformer apresentou a maior taxa de acerto. O modelo também apresentou uma diferença positiva em relação ao Baseline, embora a vantagem sobre o TF-IDF tenha sido pequena.

O experimento demonstra que a representação dos dados pode influenciar o desempenho de modelos tradicionais de Machine Learning. Entretanto, os resultados ainda não permitem afirmar que Transformers sejam universalmente superiores ao TF-IDF ou que a arquitetura esteja pronta para aplicação em produção.

Para sustentar essa conclusão, são necessárias avaliações adicionais com validação mais robusta, safras temporais reais, análise de incerteza e testes em bases independentes.

\</div>
