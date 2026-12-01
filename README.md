# TP2: Transferência de Aprendizado, Aumento de Dados e Explicabilidade

**Equipe G1 · RSNA 2019 Intracranial Hemorrhage Detection** (continuação do TP1)

Arisio Soares Andrade Filho · Júlio Sárney da Silva Silveira · Pablo Samuel Oliveira do Nascimento

Sistemas de Informação, Centro Universitário Católica de Quixadá (UniCatólica)

## Pergunta do trabalho
Modelos pré-treinados (CNN, ViT, DINO, DINOv2 e um modelo radiológico) superam o baseline clássico do TP1 (HOG + Random Forest)? Quais escolhas de pré-treino, ajuste fino e aumento de dados explicam o ganho, e as regiões usadas pelos modelos são plausíveis?

## Resultados principais
### Teste interno
AUC-ROC de "qualquer hemorragia" no teste (112.993 imagens de 2.856 pacientes), média de 3 sementes. O IC de 95% vem de bootstrap em nível de paciente.

| Modelo | Congelado | Ajuste fino [IC 95%] |
|---|---|---|
| ViT-S/16 supervisionado | 0,886 | **0,964** [0,961; 0,967] |
| DINO ViT-S/16 | 0,908 | 0,963 [0,960; 0,967] |
| ResNet50 | 0,878 | 0,963 [0,959; 0,967] |
| DINOv2-S/14 | 0,893 | 0,961 [0,959; 0,965] |
| RadImageNet ResNet50 | 0,809 | 0,951 [0,947; 0,954] |
| ConvNeXt-T | 0,889 | não treinado |

Baselines do TP1 retreinados no treino completo: HOG + Random Forest 0,856 [0,848; 0,864] e classificador trivial 0,500.

- No ajuste fino, o ViT-S/16 empata com o ResNet50 e com o DINO nos testes pareados.
- Em todos os testes pareados de congelado contra ajuste fino, o ajuste fino é superior; no RadImageNet o ganho é de 0,141 [0,135; 0,148].
- Ablações com o ViT-S/16: taxa constante 0,960; descongelamento gradual 0,962; LLRD 0,952; sem aumento 0,960; TrivialAugment 0,963.

Tabelas completas em [`results/tables/`](results/tables) e resumo em [`figures/tabelas.md`](figures/tabelas.md).

![Grad-CAM e oclusão no ViT-S/16](figures/fig_xai.png)

![ResNet50 com ajuste fino e DINO congelado](figures/fig_xai_comparacao.png)

## Teste oficial (submissão tardia)
Pontuação **privada** no teste oficial da competição (`stage_2_test`: 121.232 imagens, 3.518 exames, 3.518 pacientes, sem rótulos públicos). Nenhum paciente, exame ou imagem do teste oficial aparece no `stage_2_train` ([notebook](notebooks/contagens_teste_oficial.ipynb)). A métrica é a log-loss ponderada do desafio, em que **menor é melhor**. Cada linha usa a semente 0.

| Modelo | Congelado | Ajuste fino |
|---|---|---|
| DINO ViT-S/16 | 0,2238 | **0,0930** |
| ViT-S/16 supervisionado | 0,2290 | 0,0945 |
| DINOv2-S/14 | 0,2374 | 0,0957 |
| ResNet50 | 0,2481 | 0,0964 |
| RadImageNet ResNet50 | 0,2606 | 0,1128 |
| ConvNeXt-T | 0,2298 | não treinado |

Baselines do TP1: HOG + Random Forest 0,2065 e trivial 0,2278.

- **Ensemble de sementes, avaliado como fator separado:** a média das probabilidades das 3 sementes do ViT-S/16 marca 0,0923, contra 0,0945 da semente 0.
- **Ablações com o ViT-S/16** (base 0,0945): TrivialAugment 0,0966; descongelamento gradual 0,0985; sem aumento 0,0994; taxa constante 0,1007; LLRD 0,1105.
- Nessa métrica, nenhum extrator congelado supera o HOG + Random Forest, e só o DINO supera o trivial, embora todos exceto o RadImageNet tenham AUC maior que a do HOG no teste interno.
- Cada nota vem de uma única semente, sem intervalo de confiança. Diferenças pequenas entre linhas não permitem ordenar os modelos.

Arquivos em [`results/submissao_tardia/`](results/submissao_tardia):
- [`pontuacoes.csv`](results/submissao_tardia/pontuacoes.csv): notas privada e pública dos 19 envios;
- [`tabela.csv`](results/submissao_tardia/tabela.csv): nota privada ao lado das métricas complementares na validação;
- comprovante da página de envios: [parte 1](results/submissao_tardia/comprovante_1.jpg) e [parte 2](results/submissao_tardia/comprovante_2.jpg) (as capturas se sobrepõem e juntas mostram os 19 envios).

Nas métricas da validação, AUC-ROC, AUC-PR e log-loss não usam limiar. Para acurácia balanceada e F1, os pacientes da validação são divididos em duas metades: o limiar é escolhido em uma e medido na outra, nos dois sentidos. Como a validação também serviu para escolher época e hiperparâmetros, esses números são otimistas. Na validação, a AUC dos ajustes finos vai de 0,950 a 0,963.

## Calibração (análise posterior às notas)
No teste oficial, os extratores congelados ficaram com log-loss pior que a do HOG + Random Forest. Para testar se a causa é a calibração, as probabilidades foram recalibradas com um ajuste feito **somente na validação** e medido no teste interno. Os dois métodos ([Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)) foram definidos no código antes de calcular os resultados: Platt por saída (principal) e temperatura única (comparação). Média de 3 sementes; menor é melhor.

| Modelo (extrator congelado) | Original | Platt | Temperatura | Platt − HOG calibrado [IC 95%] |
|---|---|---|---|---|
| DINO ViT-S/16 | 0,2099 | 0,1413 | 0,1474 | −0,0576 [−0,0610; −0,0542] |
| DINOv2-S/14 | 0,2210 | 0,1518 | 0,1586 | −0,0471 [−0,0502; −0,0439] |
| ViT-S/16 supervisionado | 0,2209 | 0,1533 | 0,1600 | −0,0457 [−0,0488; −0,0425] |
| ConvNeXt-T | 0,2251 | 0,1552 | 0,1621 | −0,0439 [−0,0469; −0,0408] |
| ResNet50 | 0,2304 | 0,1625 | 0,1700 | −0,0368 [−0,0397; −0,0340] |
| RadImageNet ResNet50 | 0,2603 | 0,1966 | 0,2041 | −0,0038 [−0,0055; −0,0020] |

- O HOG + Random Forest vai de 0,2016 para 0,1996 com Platt. Nos ajustes finos, a log-loss muda no máximo 0,002.
- As cabeças lineares sem calibração previam em média de 13% a 14% para hemorragia epidural, cuja prevalência é de 0,5%.
- A AUC não muda, porque as transformações são crescentes.
- A diferença pareada usa bootstrap por paciente sobre a média das probabilidades das sementes.
- A conclusão vale para o teste interno. Não foram enviadas predições calibradas ao teste oficial, e as notas da seção anterior são das probabilidades originais.
- A causa da má calibração (possivelmente a cabeça linear não ter convergido em 20 épocas) não foi testada.

```bash
python -m src.calibracao --splits <splits.csv> --runs runs --out results/tables
```
Resultados em [`calibracao.csv`](results/tables/calibracao.csv) e [`calibracao_pareada.csv`](results/tables/calibracao_pareada.csv).

## Aumento de dados
Exemplos do treino com a política principal (usada em todos os ajustes finos) e com a alternativa (TrivialAugment). A grade é gerada por `src/grade_aumentos.py` ([notebook](notebooks/grade_aumentos.ipynb)).

![Exemplos aumentados](figures/grade_aumentos.png)

## Protocolo
- **Dados:** todo o `stage_2_train` (752.803 imagens, 1 corrompida excluída). Cada DICOM é convertido para JPEG 192×192 com três janelas de HU nos canais: cérebro (40/80), subdural (80/200) e osso (600/2800).
- **Partição fixa por paciente** (70/15/15, semente 2026), com verificação de que nenhum paciente aparece em dois conjuntos. Treino: 527.215 imagens de 13.247 pacientes. Validação: 112.594 de 2.835. Teste: 112.993 de 2.856.
- Época, hiperparâmetros e limiar são escolhidos **somente na validação**.
- O teste interno é a partição retida por paciente, com intervalos e testes pareados. O teste oficial foi avaliado por submissão tardia (seção acima).
- Mesmo orçamento para todos os ajustes finos: 3 épocas de meia passada pelo treino, resolução 160 (154 no DINOv2), lote 128 e 3 sementes.
- Estatística: IC por bootstrap por paciente na semente de AUC mediana; comparações com bootstrap pareado e DeLong sobre a média das probabilidades das sementes.
- Os casos de explicabilidade foram fixados antes da geração dos mapas: [critério](docs/xai_selection_criterion.md) e [lista](configs/xai_cases.json).

## Estrutura
| Caminho | Função |
|---|---|
| `src/prep_dicom.py` | DICOM para JPEG de 3 janelas, metadados e lista de corrompidos |
| `src/build_dataset.py`, `src/split.py`, `src/labels.py` | rótulos e partição por paciente |
| `src/data.py` | leitura das imagens e políticas de aumento (`none`, `main`, `alt`) |
| `src/models.py` | backbones pré-treinados e descongelamento gradual |
| `src/train.py` | extrator congelado (`linear`) e ajuste fino (`const`, `cosine`, `llrd`, `gradual`) |
| `src/plan.py`, `src/run_phase.py` | lista e execução dos experimentos |
| `src/baselines.py` | baselines do TP1 no treino completo |
| `src/empacotar_pesos.py` | montagem do pacote de pesos |
| `src/infer.py` | predições a partir dos pesos, sem retreinar |
| `src/stats.py`, `src/make_report.py` | métricas, intervalos, testes pareados e análise estratificada |
| `src/xai.py`, `src/run_xai.py` | Grad-CAM, oclusão, deleção e inserção, teste de sanidade |
| `src/grade_aumentos.py` | grade visual de exemplos aumentados |
| `src/submissao.py` | arquivos de submissão para o teste oficial |
| `src/metricas_validacao.py` | métricas complementares na validação |
| `src/calibracao.py` | calibração ajustada na validação e medida no teste interno |
| `notebooks/submissao_*.ipynb` | conversão do teste oficial, predições e baseline do TP1 para a submissão |
| `src/figuras.py` | figura e tabelas resumidas |
| `notebooks/reproduzir_resultados.ipynb` | **reprodução das tabelas e figuras a partir dos pesos** |
| `results/`, `figures/` | tabelas e figuras geradas |
| `tests/` | testes com dados sintéticos |

## Instalação
```bash
pip install -r requirements.txt
python -m pytest tests
```

## Dados
Os dados são da [competição da RSNA no Kaggle](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) e não são redistribuídos aqui. A conversão e a partição são determinísticas.

```bash
# conversão em 3 partes (repetir com --shard 0, 1 e 2)
python -m src.prep_dicom --dicom_dir <stage_2_train> --out_dir ich192 --size 192 --workers 4 --shard 0 --nshards 3
# junta as partes e cria o splits.csv (partição por paciente)
python -m src.build_dataset --input_root <pasta_com_as_partes> --labels <stage_2_train.csv> --out_dir ich192
```
Um arquivo está corrompido e foi excluído: `ID_6431af929` (ver [`docs/corrupted.txt`](docs/corrupted.txt)). A conversão registra esses casos em `corrupted_shard*.txt`.

## Treino
```bash
# A: extratores congelados
python -m src.run_phase --phase A --img_dir ich192 --splits ich192/splits.csv --out runs
# B: ajuste fino
python -m src.run_phase --phase B --img_dir ich192 --splits ich192/splits.csv --out runs
# C: ablação de ajuste fino, com o melhor modelo na validação
python -m src.run_phase --phase C --best_model vit_small_sup --img_dir ich192 --splits ich192/splits.csv --out runs
# D: ablação de aumento de dados
python -m src.run_phase --phase D --best_model vit_small_sup --img_dir ich192 --splits ich192/splits.csv --out runs
# baselines do TP1
python -m src.baselines --img_dir ich192 --splits ich192/splits.csv --out runs
```
Para o RadImageNet, o arquivo `ResNet50.pt` com os pesos do projeto [RadImageNet](https://github.com/BMEII-AI/RadImageNet) (cópia usada: `Lab-Rasool/RadImageNet`, no Hugging Face) deve ser salvo em `weights/radimagenet_resnet50.pt`.

## Reprodução sem retreinar
O notebook [`notebooks/reproduzir_resultados.ipynb`](notebooks/reproduzir_resultados.ipynb) executa estes passos a partir do pacote de pesos:

```bash
python -m src.infer --runs <pesos> --splits <splits.csv> --img_dir <ich192> --radimagenet_weights <ResNet50.pt> --out runs
python -m src.make_report --splits <splits.csv> --runs runs --out results/tables
python -m src.run_xai explain --cases configs/xai_cases.json --search <pesos> --img_dir <ich192> --out xai_out
python -m src.figuras --tables results/tables --xai_tables xai_out --xai_figs xai_out --out figures
```

## Submissão tardia
1. [`submissao_1_converter_teste.ipynb`](notebooks/submissao_1_converter_teste.ipynb) converte o `stage_2_test` com o mesmo pré-processamento do treino.
2. As predições a partir dos pesos publicados foram geradas em CPU, em cinco sessões: `submissao_2a`, `2b1`, `2b2`, `2c1` e `2c2_predicoes_cpu.ipynb`. O [`submissao_2_predicoes.ipynb`](notebooks/submissao_2_predicoes.ipynb) é a versão em uma única sessão com GPU, que não foi usada nas notas reportadas.
3. [`submissao_3_hog_rf.ipynb`](notebooks/submissao_3_hog_rf.ipynb) retreina o HOG + Random Forest, cujo modelo não havia sido salvo. A AUC de validação do retreino foi igual à original (0,861903).

```bash
python -m src.metricas_validacao --splits <splits.csv> --runs runs --pontuacoes results/submissao_tardia/pontuacoes.csv --out results/submissao_tardia/tabela.csv
```

## Pesos treinados
São 54 execuções, com os pesos do ajuste fino em meia precisão, as cabeças lineares dos extratores congelados e as predições dos baselines (1,3 GB).

**Download:** [ich-tp2-pesos no Kaggle](https://www.kaggle.com/datasets/arisioandrade/ich-tp2-pesos) (licença CC BY-NC-SA 4.0). O pacote foi montado com `src/empacotar_pesos.py` e fica na pasta `pesos/` do dataset.

## Hardware e custo
Treino no Kaggle com 2× Tesla T4. Por execução: ajuste fino de 22 a 35 min, extrator congelado de 3 a 6 min e HOG + Random Forest cerca de 7,5 h de CPU. Parâmetros e tempos por configuração estão em [`results/tables/main_table.csv`](results/tables/main_table.csv).
