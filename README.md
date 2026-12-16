<div align="justify">

# XGBoost vs XGBoost + Transformer: Análise de Risco de Crédito com Dados Sintéticos

## 1. Introdução e Contextualização do Problema

<p align="justify">Na concessão e gestão de crédito, modelos de aprendizado de máquina baseados em árvores de decisão, como XGBoost e LightGBM, são amplamente utilizados devido à sua capacidade de identificar padrões em dados estruturados e apresentar bom desempenho em problemas de classificação. Entretanto, quando o histórico financeiro e comportamental dos clientes é representado exclusivamente por estatísticas agregadas, como média, soma, máximo e quantidade de eventos, uma informação importante pode ser perdida: a ordem temporal em que as movimentações ocorreram.</p>

<p align="justify">Considere dois clientes que apresentam exatamente os mesmos valores financeiros agregados, mas possuem históricos de movimentações diferentes. Um deles pode apresentar uma sequência de eventos financeiros compatível com um comportamento saudável, enquanto o outro pode apresentar sinais de deterioração financeira, como atrasos de faturas, movimentações atípicas e alterações no padrão de consumo. Quando esses históricos são reduzidos a estatísticas, ambos podem apresentar características numéricas praticamente indistinguíveis.</p>

<p align="justify">Esse cenário evidencia uma limitação das abordagens exclusivamente tabulares: embora consigam identificar relações entre variáveis estruturadas, elas não preservam necessariamente a ordem e o encadeamento dos acontecimentos que compõem a trajetória financeira de um cliente.</p>

<p align="justify">Para investigar essa limitação, este projeto compara três abordagens: um modelo baseline baseado exclusivamente em variáveis agregadas, um modelo que combina essas variáveis com representações textuais obtidas por TF-IDF e uma arquitetura híbrida que utiliza embeddings gerados por um Transformer em conjunto com o XGBoost.</p>

<p align="justify">O objetivo é demonstrar, por meio de uma simulação controlada com dados sintéticos, como a incorporação de informações sequenciais pode melhorar a capacidade de discriminação de risco quando as estatísticas agregadas não são suficientes para distinguir bons e maus pagadores.</p>

## 2. Contextualização de Mercado: Quais Bancos e Instituições Utilizam Essas Abordagens?

<p align="justify">Na indústria financeira, modelos baseados em Gradient Boosting, como XGBoost e LightGBM, são utilizados em diferentes aplicações de risco de crédito, prevenção a fraudes e avaliação de comportamento financeiro. Paralelamente, arquiteturas baseadas em Transformers vêm sendo exploradas para representar sequências de transações e históricos comportamentais.</p>

<p align="justify">Entretanto, instituições financeiras raramente divulgam detalhes completos sobre as combinações específicas de algoritmos, embeddings e modelos utilizados em cada linha de crédito. Essas informações podem envolver segredo industrial, governança de modelos e requisitos regulatórios.</p>

As principais abordagens relacionadas ao projeto são:

1. **Modelos de Gradient Boosting:** utilizados em problemas de classificação e avaliação de risco com dados tabulares estruturados.
2. **Transaction Foundation Models (TFMs):** arquiteturas baseadas em Transformers que aprendem representações vetoriais a partir de sequências de transações financeiras.
3. **Modelos híbridos:** utilização de embeddings sequenciais em conjunto com modelos de boosting ou ensembles para tarefas de crédito, fraude e autorização de transações.
4. **Governança de modelos:** monitoramento de desempenho, explicabilidade, validação e acompanhamento de mudanças no comportamento dos dados (*data drift*).

<p align="justify">O padrão arquitetônico investigado neste projeto consiste em utilizar um Transformer como mecanismo de representação sequencial e um modelo XGBoost como classificador final. Essa abordagem permite combinar informações temporais com variáveis tabulares tradicionais.</p>

## 3. Objetivo e Metodologia Experimental

<p align="justify">O experimento avalia a hipótese de que a ordem temporal dos eventos financeiros contém informações preditivas que podem desaparecer quando o histórico do cliente é resumido por estatísticas agregadas.</p>

<p align="justify">Para isso, foram gerados 3.600 clientes sintéticos, distribuídos em 12 safras mensais, com 300 clientes por mês e proporção de 50% de maus pagadores.</p>

A divisão dos dados respeitou a ordem temporal:

| Conjunto | Safras | Clientes |
|---|---|---:|
| Treinamento | 1 a 8 | 2.400 |
| Teste fora do tempo | 9 a 12 | 1.200 |
| Total | 1 a 12 | 3.600 |

<p align="justify">A separação temporal permite avaliar os modelos em safras posteriores às utilizadas durante o treinamento, simulando uma situação na qual o sistema precisa classificar novos clientes sem utilizar informações futuras.</p>

### 3.1. Construção dos Dados Sintéticos

<p align="justify">A geração dos dados foi estruturada para criar dois perfis de clientes com os mesmos valores financeiros, mas com sequências de eventos diferentes. Ambos compartilham o seguinte vetor de valores:</p>

```python
[150, 3000, 150, 2000, 50, 500, 1000]
```

<p align="justify">Consequentemente, as estatísticas agregadas utilizadas no experimento apresentam os mesmos valores para os dois perfis:</p>

- `media_valor`: média das movimentações.
- `max_valor`: maior valor registrado.
- `qtd_eventos`: quantidade de eventos.
- `soma_valor`: soma dos valores movimentados.

<p align="justify">A distinção entre as classes está na sequência de eventos representada pela variável <code>frase</code> e nos padrões sequenciais identificados a partir dela.</p>

Essa construção permite investigar diretamente o efeito da perda da ordem temporal na representação tabular dos clientes.

## 4. Arquiteturas Comparadas

O experimento compara três configurações:

### 4.1. Modelo 1 — Baseline (Somente Variáveis Agregadas)

<p align="justify">A primeira abordagem utiliza exclusivamente as variáveis numéricas agregadas para treinar o XGBoost. O modelo não recebe a sequência textual dos eventos, dependendo apenas das estatísticas financeiras tradicionais.</p>

### 4.2. Modelo 2 — Baseline + TF-IDF

<p align="justify">A segunda abordagem combina as variáveis agregadas com representações textuais produzidas pelo TF-IDF, utilizando <code>ngram_range=(1, 2)</code>. Dessa forma, além das informações numéricas, o modelo recebe representações dos eventos individuais e de suas combinações em pares consecutivos.</p>

<p align="justify">Essa configuração permite avaliar quanto da informação sequencial pode ser recuperada por meio de técnicas tradicionais de representação textual.</p>

### 4.3. Modelo 3 — Baseline + Transformer

<p align="justify">A terceira abordagem utiliza o modelo <code>all-MiniLM-L6-v2</code> para transformar as sequências de eventos em embeddings vetoriais. Essas representações são combinadas com as variáveis agregadas e utilizadas como entrada para o XGBoost.</p>

<p align="justify">Diferentemente das estatísticas tradicionais, os embeddings representam os eventos em um espaço vetorial aprendido pelo Transformer, permitindo incorporar informações contextuais da sequência textual.</p>

## 5. Resultados no Conjunto de Teste (Safras 9–12)

<p align="justify">Os três modelos foram avaliados utilizando AUC, KS e Gini, métricas que permitem analisar a capacidade de discriminação entre bons e maus pagadores.</p>

| Modelo | AUC | KS | Gini | Interpretação |
|---|---:|---:|---:|---|
| Baseline (somente média) | 0,5000 | 0,0000 | 0,0000 | Sem capacidade de discriminação. |
| Baseline + TF-IDF | 1,0000 | 1,0000 | 1,0000 | Separação perfeita no teste. |
| Baseline + Transformer | 1,0000 | 1,0000 | 1,0000 | Separação perfeita no teste. |

### 5.1. Análise dos Resultados

**Baseline — Somente variáveis agregadas**

<p align="justify">O modelo baseline apresentou AUC de 0,5000, KS de 0,0000 e Gini de 0,0000. Esses resultados demonstram ausência de capacidade discriminatória entre bons e maus pagadores. Como os valores agregados são idênticos entre os perfis, o modelo não encontra informações suficientes para distinguir as classes.</p>

**Baseline + TF-IDF**

<p align="justify">A inclusão das representações TF-IDF elevou todas as métricas para 1,0000. Isso demonstra que os padrões presentes nas sequências de eventos fornecem informações capazes de separar integralmente as classes no conjunto de teste.</p>

**Baseline + Transformer**

<p align="justify">A arquitetura híbrida com Transformer também alcançou AUC, KS e Gini iguais a 1,0000. Os embeddings produzidos pelo <code>all-MiniLM-L6-v2</code> permitiram ao XGBoost identificar padrões presentes nas sequências de eventos que não estavam disponíveis nas variáveis agregadas.</p>

<p align="justify">Neste experimento, tanto TF-IDF quanto Transformer atingiram o limite máximo das métricas. Portanto, não foi observada superioridade discriminatória do Transformer em relação ao TF-IDF.</p>

## 6. Análise de Caso Concreto: O Cliente que a Média Enganou

<p align="justify">Um dos exemplos mais relevantes do experimento é o de um cliente pertencente à Safra 9, classificado como <code>target = 1</code>, correspondente à classe MAU (*default*).</p>

A sequência de eventos registrada foi:

```text
compra_mercado
salario
compra_mercado
troca_celular
troca_email
pix_madrugada
atraso_fatura
```

As características financeiras agregadas apresentadas pelo cliente foram:

| Variável | Valor |
|---|---:|
| Média das movimentações | 978,57 |
| Soma das movimentações | 6.850,00 |
| Classe real | MAU (default) |

As previsões dos modelos foram:

| Modelo | Risco estimado | Classificação |
|---|---:|---|
| Baseline | 50,00% | Não identificou corretamente pelo limiar de 0,5 |
| Baseline + Transformer | 99,92% | Identificou corretamente |

<p align="justify">O modelo baseline não conseguiu identificar o risco do cliente porque as estatísticas agregadas não apresentavam informações suficientes para diferenciá-lo dos demais perfis. Em contrapartida, o modelo com Transformer identificou sinais presentes na trajetória sequencial, especialmente a combinação de movimentações e o evento de atraso de fatura.</p>

<p align="justify">Esse exemplo demonstra como duas trajetórias financeiras podem apresentar estatísticas semelhantes, mas representar comportamentos de risco diferentes. A sequência dos acontecimentos acrescenta uma dimensão informacional que não está necessariamente presente nas médias e somas.</p>

## 7. Análise Visual dos Resultados


<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig1.png">
</p>

<p align="center">
  Figura 1 — Estabilidade do KS por Safra 
</p>



<p align="justify">O gráfico apresenta a evolução mensal do KS nas safras 9 a 12, permitindo comparar a capacidade discriminatória dos três modelos ao longo do período de teste.</p>

**O que observar:** comparar o comportamento do Baseline, Baseline + TF-IDF e Baseline + Transformer para verificar a consistência temporal dos resultados fora da base de treinamento.

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig2.png">
</p>
<p align="center">
  Figura 2 — Curva ROC Comparativa
</p>



<p align="justify">A curva ROC permite visualizar a relação entre a taxa de verdadeiros positivos e a taxa de falsos positivos para diferentes limiares de classificação.</p>

**O que observar:**

- Baseline: AUC de 0,5000, equivalente à linha diagonal de referência.
- Baseline + TF-IDF: AUC de 1,0000, com separação perfeita.
- Baseline + Transformer: AUC de 1,0000, também com separação perfeita.

<p align="center">
  <img src="https://github.com/rodfloripa/Projeto112/blob/main/fig3.png">
</p>

<p align="center">
  Figura 3 — Importância das Features no Modelo Transformer
</p>

<p align="justify">O gráfico apresenta a importância das variáveis utilizadas pelo XGBoost na arquitetura híbrida com Transformer.</p>

**O que observar:**

- `emb_0` apresenta importância de 1,0.
- As demais dimensões listadas no Top 10 (`emb_259` a `emb_251`) apresentam importância de 0,0.
- As variáveis agregadas não aparecem como determinantes da separação apresentada pelo modelo.

<p align="justify">Esse resultado indica que a árvore concentrou sua decisão em uma única dimensão do embedding. Entretanto, a importância de uma variável não demonstra, isoladamente, que ela representa uma característica semanticamente interpretável ou que o Transformer tenha aprendido uma representação temporal robusta.</p>

## 8. Limitações do Experimento

<p align="justify">Apesar dos resultados expressivos, é importante considerar as limitações da simulação para evitar conclusões que não sejam sustentadas pelo experimento.</p>

### 8.1. Separação Perfeita das Classes

<p align="justify">AUC e KS iguais a 1,0000 indicam separação perfeita no conjunto de teste. Entretanto, esse resultado decorre da construção determinística dos dados sintéticos, na qual os eventos e seus padrões estão diretamente associados às classes.</p>

<p align="justify">Como não existe sobreposição significativa entre as sequências de bons e maus pagadores, os modelos TF-IDF e Transformer conseguem identificar integralmente os padrões utilizados na geração dos dados.</p>

### 8.2. Ausência de Ruído e Variabilidade

<p align="justify">O experimento não introduz variações estocásticas suficientes nos valores financeiros, nas sequências de eventos ou na associação entre os padrões comportamentais e as classes. Em uma situação real, clientes com comportamentos semelhantes podem apresentar resultados de crédito diferentes.</p>

### 8.3. Comparação entre TF-IDF e Transformer

<p align="justify">Como ambas as abordagens atingiram o limite máximo das métricas, não é possível concluir que o Transformer seja superior ao TF-IDF. O experimento demonstra que representações sequenciais podem acrescentar informação preditiva, mas não estabelece qual técnica apresenta melhor generalização em cenários realistas.</p>

### 8.4. Interpretabilidade dos Embeddings

<p align="justify">A concentração da importância em <code>emb_0</code> merece investigação adicional. É necessário verificar se essa dimensão está capturando um padrão representativo da sequência ou se está funcionando como um identificador indireto da classe utilizada na geração sintética.</p>

## 9. Próximos Passos

<p align="justify">Para aproximar o experimento de uma situação real de concessão de crédito, recomenda-se ampliar a variabilidade dos dados e introduzir cenários nos quais os padrões comportamentais não determinem diretamente a classe.</p>

As principais evoluções propostas são:

1. **Ruído estocástico:** introduzir variações nos valores financeiros e nas sequências de eventos.
2. **Sobreposição entre classes:** permitir que bons e maus pagadores apresentem comportamentos parcialmente semelhantes.
3. **Variações na sequência:** modificar a ordem de determinados eventos sem alterar necessariamente o resultado financeiro.
4. **Data drift:** introduzir mudanças graduais nos padrões comportamentais entre as safras.
5. **Comparação entre representações:** avaliar TF-IDF e Transformer em condições nas quais nenhum dos dois modelos consiga atingir separação perfeita.
6. **Validação temporal ampliada:** testar a estabilidade dos modelos em períodos posteriores e com diferentes distribuições de clientes.
7. **Explicabilidade:** investigar a contribuição das dimensões dos embeddings e das variáveis agregadas para as decisões do XGBoost.

## 10. Conclusão

<p align="justify">O experimento demonstrou que a utilização exclusiva de estatísticas agregadas pode ser insuficiente para identificar padrões de risco quando a informação relevante está presente na ordem e no encadeamento dos eventos financeiros.</p>

<p align="justify">O modelo baseline apresentou desempenho equivalente ao acaso, com AUC de 0,5000. Por outro lado, as arquiteturas que incorporaram representações sequenciais por TF-IDF e Transformer alcançaram AUC e KS iguais a 1,0000 no conjunto de teste.</p>

<p align="justify">O principal resultado não é a superioridade do Transformer sobre o TF-IDF, pois ambos atingiram o mesmo desempenho. A contribuição do experimento está em demonstrar que a incorporação de informações sequenciais pode recuperar sinais que desaparecem quando o histórico financeiro é reduzido a estatísticas agregadas.</p>

<p align="justify">A arquitetura híbrida XGBoost + Transformer representa, portanto, uma alternativa interessante para investigar problemas nos quais a trajetória comportamental do cliente contém informações relevantes para a classificação. Entretanto, a comprovação de sua vantagem em aplicações reais depende de testes com dados mais complexos, ruído, sobreposição entre classes, mudanças temporais e validação rigorosa fora da amostra.</p>

</div>
