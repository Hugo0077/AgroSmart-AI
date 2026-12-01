# 🌱 AgroSmart AI

**Sistema Inteligente de Recomendação de Cultivos Agrícolas Utilizando Aprendizado de Máquina**

O AgroSmart AI é um protótipo acadêmico desenvolvido como trabalho final da disciplina de Inteligência Artificial, com o objetivo de classificar culturas agrícolas com base nas características do solo e nas condições climáticas.

O sistema utiliza algoritmos de aprendizado de máquina supervisionado para analisar sete atributos e estimar a cultura agrícola mais compatível com os padrões presentes no conjunto de dados.

**Aviso:** trata-se de um sistema experimental. As previsões não constituem recomendações agronômicas profissionais e não garantem produtividade ou viabilidade de cultivo em condições reais.

## 1. Tecnologias utilizadas

- Python 3.11
- pandas 3.1.1
- scikit-learn 1.9.1
- Streamlit 1.67.0
- joblib 1.6.0
- NumPy
- Matplotlib
- Seaborn
- pytest
- Git e GitHub

As dependências utilizadas estão registradas no arquivo `requirements.txt`.

## 2. Conjunto de dados

**Nome:** Crop Recommendation Dataset

**Autor da publicação:** Atharva Ingle

**Plataforma:** Kaggle

**Fonte:** https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

O dataset contém:

- 2.200 registros.
- 7 atributos de entrada.
- 22 culturas agrícolas.
- 100 registros para cada cultura.
- Nenhum valor ausente.
- Nenhum registro completamente duplicado.

### Atributos

| Atributo | Descrição |
|---|---|
| N | Nitrogênio do solo |
| P | Fósforo do solo |
| K | Potássio do solo |
| temperature | Temperatura em °C |
| humidity | Umidade relativa (%) |
| ph | pH do solo |
| rainfall | Precipitação em mm |
| label | Cultura agrícola — variável-alvo |

Os atributos `N`, `P` e `K` representam razões do conteúdo de nutrientes no solo, sem unidade documentada; por isso, são tratados como índices numéricos, e não como concentrações físicas verificadas. A precipitação (`rainfall`) é expressa em milímetros (mm), mas não há período de referência documentado. Conforme a descrição de origem do conjunto, os dados foram construídos por aumento de dados a partir de bases de chuva, clima e fertilizantes disponíveis para a Índia; o procedimento de aumento não foi detalhado.

**Licença do dataset:** Apache License 2.0, conforme informação informada pela equipe após consulta à fonte em **27/11/2026**. Texto da licença: https://www.apache.org/licenses/LICENSE-2.0. A cópia do CSV não é redistribuída neste repositório.

O CSV original não é incluído no repositório. Para reproduzir os experimentos, deve ser baixado diretamente da fonte.

## 3. Instalação

### Requisitos

- Python 3.11
- Git
- Conexão com a internet para instalar dependências
- Dataset original para reproduzir o treinamento
- A aplicação online não precisa do CSV original, pois utiliza o pipeline salvo

Clone o repositório:
```bash
git clone https://github.com/Hugo0077/AgroSmart-AI.git
cd AgroSmart-AI
```

### Criar ambiente virtual — Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instalar as dependências:
```powershell
python -m pip install -r requirements.txt
```

### Preparação dos dados

Baixe o dataset no Kaggle, extraia o arquivo CSV e coloque-o no seguinte caminho:
```text
data/Crop_recommendation.csv
```

## 4. Executar a aplicação

Como o repositório inclui o pipeline treinado em `models/model.joblib`, não é necessário repetir o treinamento para utilizar a aplicação.

Execute:
```powershell
python -m streamlit run app/main.py
```

Acesse:

http://localhost:8501

A interface permite informar os sete atributos e apresenta a cultura prevista, sua probabilidade estimada, as três culturas mais prováveis e a importância global dos atributos do modelo.

O sistema também valida entradas e apresenta avisos quando os dados informados estão fora das faixas observadas no conjunto de dados.

## 5. Reproduzir os experimentos

### Análise exploratória
```powershell
python src/inspect_data.py
python src/eda.py
python src/eda_artigo.py
```

A análise inclui estatísticas descritivas, distribuição das culturas, correlações e identificação de possíveis outliers pelo método IQR. O script `eda_artigo.py` gera figuras complementares para o artigo e apresenta a distribuição de outliers entre as culturas.

Os registros extremos foram mantidos inicialmente, pois diferenças entre culturas podem produzir valores considerados extremos na distribuição geral.

### Treinamento
```powershell
python src/train.py
```

O treinamento utiliza:

- 70% dos registros para treinamento.
- 15% para validação.
- 15% para teste.
- Divisão estratificada.
- Semente aleatória 42.
- Busca de hiperparâmetros com GridSearchCV e três partições de validação cruzada.
- F1-macro como métrica principal de comparação.

São avaliadas três abordagens:

1. DummyClassifier — baseline.
2. Random Forest.
3. Support Vector Machine (SVM).

O pré-processamento necessário é realizado dentro do pipeline, evitando ajustar transformações com informações do conjunto de teste.

O `src/train.py` grava os relatórios, mas **preserva o modelo existente** em `models/model.joblib` por padrão. Para substituir intencionalmente o modelo publicado, utilize `python src/train.py --overwrite-model`, após verificar os resultados e criar um backup. O teste final não deve orientar novos ajustes de hiperparâmetros.

### Relatórios e figuras do artigo

Execute os comandos a partir da **raiz do projeto** (`AgroSmart-AI/`):

```powershell
python src/report.py
python src/verificar_modelo.py
python src/figuras_resultados.py
```

- `report.py` gera a matriz de confusão, a importância por redução de impureza e `artigo/resultados/metricas_por_classe.csv`.
- `verificar_modelo.py` avalia o pipeline salvo no conjunto de teste e grava `artigo/resultados/analise_erros.csv` e `artigo/resultados/importancia_permutacao.csv` (esta última calculada na validação).
- `figuras_resultados.py` gera as figuras de matriz de confusão e comparação de importâncias usadas na seção de resultados do artigo.
- `error_analysis.py` contém funções auxiliares importadas pelos dois scripts anteriores; **não é necessário executá-lo diretamente**.
- `eda_artigo.py` complementa a EDA com gráficos para o artigo e uma análise de outliers pelo método IQR.

Os resultados CSV são mantidos em `artigo/resultados/`, enquanto as imagens são salvas em `artigo/figuras/`.

Para visualizar o CSV gerado pelo treinamento e atualizar o gráfico de comparação (sem retreinar):
```powershell
python src/cv_report.py
python src/plot_cv.py
```

## 6. Resultados experimentais

### Comparação dos modelos

| Modelo | F1-macro médio CV | Desvio-padrão CV |
|---|---:|---:|
| DummyClassifier | 0,003899 | 0,000003 |
| Random Forest | **0,992861** | **0,000918** |
| SVM | 0,986948 | 0,003223 |

O Random Forest apresentou o melhor desempenho entre os modelos avaliados. Os desvios-padrão refletem as três partições da validação cruzada. O relatório `artigo/resultados/comparacao_modelos_cv.csv` também contém o F1-macro no conjunto separado de validação.

**Hiperparâmetros selecionados:**

- `n_estimators = 100`
- `max_depth = 15`
- `random_state = 42`

### Avaliação final do Random Forest

| Métrica | Resultado |
|---|---:|
| Acurácia | 0,993939 |
| F1-macro | 0,993933 |
| AUC-ROC multiclasse OvR | 1,000000 |
| Amostras de teste | 330 |
| Classificações corretas | 328 |
| Classificações incorretas | 2 |

Os erros observados foram:

- 1 amostra de blackgram classificada como milho.
- 1 amostra de arroz classificada como juta.

### Importância dos atributos por redução de impureza

| Atributo | Importância |
|---|---:|
| Precipitação | 0,236077 |
| Umidade | 0,206864 |
| Potássio | 0,167713 |
| Fósforo | 0,149242 |
| Nitrogênio | 0,112458 |
| Temperatura | 0,072392 |
| pH | 0,055254 |

Os valores acima foram calculados por **redução de impureza** no Random Forest. A análise complementar de **importância por permutação**, calculada no conjunto de validação com queda no F1-macro, está em `artigo/resultados/importancia_permutacao.csv` e é comparada visualmente em `artigo/figuras/fig4_importancias.png`. As duas medidas têm interpretações distintas e não demonstram causalidade.

Os resultados apresentados foram obtidos experimentalmente no conjunto de dados utilizado. Não representam garantia de desempenho em propriedades agrícolas reais. A elevada acurácia deve ser interpretada considerando a origem do conjunto, construído por aumento de dados; não houve avaliação externa em dados coletados diretamente em propriedades agrícolas.

## 7. Testes automatizados

O projeto inclui testes para verificar:

- Presença dos sete atributos.
- Retorno de uma classe válida.
- Probabilidades entre 0 e 1 e soma igual a 1.
- Rejeição de colunas ausentes.
- Validação de pH e umidade.
- Tratamento de valores inválidos ou ausentes.
- Avisos para entradas fora das faixas observadas no conjunto de dados.
- Consistência das colunas e métricas no CSV de comparação dos modelos.
- Verificação do melhor F1-macro médio de validação cruzada entre os modelos.

Para executar:

```powershell
python -m pytest tests/ -v
```

**Resultado registrado:** 13 testes aprovados em Python 3.11.7 (Windows), incluindo os três testes de relatórios.

A versão anterior da suíte também foi executada em um segundo ambiente virtual. Após as correções, os 13 testes foram aprovados no ambiente principal; a aplicação pública também realizou uma previsão funcional.

## 8. Estrutura do projeto

```text
AgroSmart-AI/
├── app/
│   ├── main.py
│   └── validation.py
├── artigo/
│   ├── figuras/                 # Gráficos, arquitetura e telas do artigo
│   └── resultados/
│       ├── analise_erros.csv
│       ├── comparacao_modelos_cv.csv
│       ├── importancia_permutacao.csv
│       └── metricas_por_classe.csv
├── data/
│   └── Crop_recommendation.csv # Arquivo local, não versionado
├── models/
│   └── model.joblib
├── notebooks/
│   └── analise_exploratoria_agrosmart.ipynb
├── secoes/                     # Rascunhos e material de apoio ao artigo
├── src/
│   ├── inspect_data.py
│   ├── eda.py
│   ├── eda_artigo.py
│   ├── train.py
│   ├── report.py
│   ├── cv_report.py
│   ├── plot_cv.py
│   ├── error_analysis.py
│   ├── verificar_modelo.py
│   └── figuras_resultados.py
├── tests/
│   ├── test_pipeline.py
│   ├── test_validation.py
│   └── test_reports.py
├── requirements.txt
├── .gitignore
└── README.md
```

O arquivo `data/Crop_recommendation.csv` deve ser baixado da fonte original e mantido localmente: **não está versionado no GitHub**. Os arquivos de `artigo/resultados/` contêm os CSVs de apoio às análises, e `artigo/figuras/` reúne as imagens utilizadas no artigo. A pasta `secoes/` reúne rascunhos e documentos de apoio à redação científica.

## 9. Limitações e considerações éticas

O AgroSmart AI foi desenvolvido para fins acadêmicos e apresenta limitações importantes:

- O dataset não foi validado pelos autores deste projeto em propriedades agrícolas brasileiras.
- Conforme a descrição de sua origem, foi construído por aumento de dados a partir de bases indianas de chuva, clima e fertilizantes, sem documentação de coleta em propriedades agrícolas específicas nem descrição detalhada do procedimento de aumento.
- As previsões dependem dos padrões presentes no conjunto de dados.
- Os resultados de teste não garantem generalização para regiões ou condições não representadas.
- As probabilidades estimadas não foram submetidas a uma avaliação específica de calibração.
- O sistema não considera todos os fatores relevantes para uma decisão agrícola, como custo, disponibilidade hídrica, pragas, produtividade e condições locais.
- A origem e representatividade dos dados precisam ser consideradas antes de qualquer aplicação prática.

A utilização da ferramenta deve ser restrita a demonstrações e experimentos acadêmicos, não substituindo profissionais da área agronômica.

## 10. Vídeo de demonstração

**Link:** a adicionar após a gravação.

**Aplicação pública:** https://agrosmart-ai-v2.streamlit.app

O vídeo demonstrará a aplicação em funcionamento, as entradas utilizadas, os resultados do modelo e suas limitações.

## 11. Uso de inteligência artificial generativa

Ferramentas de IA generativa foram utilizadas como apoio ao planejamento, desenvolvimento, revisão de código, depuração e organização documental.

Os resultados numéricos apresentados são provenientes dos experimentos realizados com os modelos de aprendizado de máquina.

O artigo científico incluirá uma declaração específica de uso de IA generativa conforme as exigências da disciplina.

## 12. Contexto acadêmico

Projeto desenvolvido para a disciplina de Inteligência Artificial, período 2026.2, da Universidade Federal do Maranhão (UFMA).

**Docente:** Profa. Dra. Alana Oliveira.

**Equipe:** 

- AYSLAN GUILHERME DA LUZ DIAS
- PEDRO EDUARDO PINHO COIMBRA 
- HUGO LEONARDO SILVA MATOS 
- ROMULO DE SOUSA VALE

**Repositório:** https://github.com/Hugo0077/AgroSmart-AI

