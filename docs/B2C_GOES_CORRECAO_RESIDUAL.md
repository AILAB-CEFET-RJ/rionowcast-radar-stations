# B2c: correção residual condicional de B2b por GOES-16 C13

## Hipótese

O diagnóstico de 2022 não encontrou associação global útil entre a dinâmica
local de C13 e o resíduo de B2b. O sinal aparece somente no subconjunto em que
B2b já prevê chuva acima de 1 mm/15 min, principalmente em T+60 e T+75. B2c
testa, portanto, uma hipótese restrita: C13 pode calibrar a confiabilidade de
uma extrapolação intensa e distante; ele não é proposto como fusão geral nem
como estimador de advecção.

O nome B2c é intencional: `B3` já designa o ensemble B2b+C3R.

## Regra causal

Para cada previsão B2b, o corretor usa apenas cinco cenas C13 encerradas no
último instante de entrada. Ele só pode alterar a previsão se houver as cinco
cenas válidas, o horizonte for ao menos quatro (T+60) e B2b prever mais de
1 mm/15 min. Fora desse gate, a saída é exatamente B2b.

O alvo do corretor é o resíduo em espaço `log1p`:

\[
r=\log(1+y)-\log(1+\widehat y_{B2b}).
\]

Uma Ridge por horizonte recebe `log1p` da previsão B2b e as cinco estatísticas
locais C13 do diagnóstico: média e mínimo da última cena, média histórica,
diferença última--primeira cena e tendência linear. A escala da correção é
selecionada entre 0, 0,25, 0,5 e 1. A alternativa zero é obrigatória: se ela
for escolhida, a evidência não sustenta aplicar o satélite.

## Protocolo sem vazamento

O arquivo de treino de B2c deve conter previsões B2b **fora da amostra**. Não
se deve ajustar B2c com previsões in-sample de uma Ridge B2b, pois seus
resíduos seriam otimistas. Gere previsões por origem temporal expansiva, por
exemplo: 2012--2016 $\to$ validação 2017 $\to$ teste 2018; 2012--2017
$\to$ validação 2018 $\to$ teste 2019; e assim sucessivamente até 2021.
Use os hiperparâmetros finais já fixados de B2b (`alpha=10`, peso de fluxo
`0,6`) nas quatro dobras, para que seus resíduos correspondam à baseline que
B2c corrigirá. Concatene somente os testes históricos (2018--2021) para
treinar B2c.

```bash
dataset=data/datasets/radar_sumare_2012_2024_15min_128_audited_v3
mapping=configs/mapeamento_pixel_estacao_alertario_historical_v1.csv
oof=outputs/evaluation_records/B2b-audited-v3-oof
mkdir -p "$oof"

for spec in '2012-2016 2017 2018' '2012-2017 2018 2019' \
            '2012-2018 2019 2020' '2012-2019 2020 2021'; do
  read -r train val test <<< "$spec"
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -u -m nowcasting.cli.evaluate_optical_flow_blend \
    --dataset-root "$dataset" --mapping "$mapping" \
    --mapping-height-orig 654 --mapping-width-orig 656 \
    --train-years "$train" --val-years "$val" --test-years "$test" \
    --step 5 --stride 5 --neighborhood-radius 2 \
    --fixed-ridge-alpha 10 --fixed-blend-weight 0.6 \
    --forecast-records "$oof/B2b-oof-$test.parquet" \
    --run-name "B2b-oof-$test-fixed-a10-w06"
done
```

Depois, anexe C13 causal aos três grupos de registros com
`scripts/analysis/analyze_b2b_goes_residuals.py`. Ajuste a Ridge de B2c nos
registros históricos, escolha `alpha` e escala exclusivamente em 2022 e
aplique a configuração congelada em 2023--2024. Como esse teste já orientou a
investigação anterior, o resultado em 2023--2024 é exploratório.

O comando abaixo concatena apenas esses testes históricos já anotados e, por
padrão, recusa qualquer ano posterior a 2021:

```bash
PYTHONPATH=src python -m nowcasting.cli.prepare_b2c_oof_records \
  --inputs outputs/analysis/goes16/b2c/oof_2018.parquet \
           outputs/analysis/goes16/b2c/oof_2019.parquet \
           outputs/analysis/goes16/b2c/oof_2020.parquet \
           outputs/analysis/goes16/b2c/oof_2021.parquet \
  --output outputs/analysis/goes16/b2c/train_oof_2018_2021.parquet \
  --summary outputs/analysis/goes16/b2c/train_oof_2018_2021.json
```

## Execução

```bash
PYTHONPATH=src python -u -m nowcasting.cli.calibrate_b2c_goes_residual \
  --train-records outputs/analysis/goes16/b2c/train_oof_2018_2021.parquet \
  --validation-records outputs/analysis/goes16/b2c/validation_2022.parquet \
  --test-records outputs/analysis/goes16/b2c/test_2023_2024.parquet \
  --ridge-alphas 0.1,1,10,100 \
  --correction-scales 0,0.25,0.5,1 \
  --minimum-horizon 4 --minimum-prediction 1 \
  --experiment-id B2c-B2b-GOES-residual \
  --validation-output outputs/evaluation_records/B2c-goes/validation/B2c.parquet \
  --test-output outputs/evaluation_records/B2c-goes/test/B2c.parquet \
  --summary outputs/analysis/evaluation/B2c-goes/summary.json
```

Compare os Parquets B2c e B2b com o avaliador/bootstrap canônico, reportando
globalmente e dentro do gate. Um ganho global pequeno é esperado, pois o gate
é deliberadamente raro; a interpretação exige também verificar se B2c piora
os eventos fortes e se a escala zero foi rejeitada na validação.

## Congelamento de B2c-v1

Depois de confirmar a hipótese em uma janela temporal posterior, não se deve
reexecutar a busca de `alpha`, escala, gate ou limiares de alerta usando esses
novos dados. O comando abaixo reaplica a decisão tomada em 2022
(`alpha=0,1`, escala `1`, horizonte mínimo `4` e previsão mínima `1`), ajusta
os coeficientes somente no OOF de 2018--2021 e grava o artefato auditável
`B2c-v1.json`. Ele inclui os coeficientes e as estatísticas de normalização por
horizonte, hashes SHA-256 das entradas e as métricas de 2022.

```bash
PYTHONPATH=src python -u -m nowcasting.cli.calibrate_b2c_goes_residual \
  --train-records outputs/analysis/goes16/b2c/train_oof_2018_2021.parquet \
  --validation-records outputs/analysis/goes16/b2c/validation_2022/b2b_goes_residual_records.parquet \
  --test-records outputs/analysis/goes16/b2c/validation_2022/b2b_goes_residual_records.parquet \
  --fixed-ridge-alpha 0.1 --fixed-correction-scale 1 \
  --minimum-horizon 4 --minimum-prediction 1 \
  --experiment-id B2c-v1-frozen \
  --validation-output outputs/evaluation_records/B2c-v1/validation/B2c.parquet \
  --test-output outputs/evaluation_records/B2c-v1/replay_2022/B2c.parquet \
  --summary outputs/analysis/evaluation/B2c-v1/freeze_summary.json \
  --frozen-model-output outputs/models/B2c-v1.json
```

O uso de 2022 também em `--test-records` nesse comando é apenas uma
reprodução de controle: a saída não é uma nova avaliação. Resultados de 2023
em diante devem ser produzidos aplicando esse artefato, sem alterar seu
conteúdo. A rotina de aplicação direta abaixo é o ponto de partida para o
pipeline operacional.

## Aplicação sem recalibração

`nowcasting.cli.apply_b2c_frozen_model` aplica o artefato a um Parquet B2b já
enriquecido com C13 causal. Ele não lê colunas de observação, não calcula
métricas e não ajusta coeficientes. O resumo registra hashes do modelo e da
entrada, quantidade de linhas que passaram no gate e quantidade efetivamente
corrigida. Assim, o mesmo comando pode ser usado em *shadow mode* quando os
alvos ainda não estiverem disponíveis.

```bash
PYTHONPATH=src python -u -m nowcasting.cli.apply_b2c_frozen_model \
  --model outputs/models/B2c-v1.json \
  --input-records outputs/analysis/goes19/b2c_confirmation_2026/b2b_goes_residual_records.parquet \
  --output outputs/evaluation_records/B2c-v1/replay_2026/B2c.parquet \
  --summary outputs/analysis/evaluation/B2c-v1/replay_2026.json \
  --experiment-id B2c-v1-frozen
```

Esse replay é uma verificação de implantação, não uma nova seleção nem uma
nova avaliação científica. Para uso contínuo, a etapa anterior deve produzir
o mesmo contrato de Parquet causal: previsões B2b e as cinco variáveis C13.

### Pipeline de sombra B2b--B2c

Quando o produtor operacional disponibilizar um Parquet de previsões B2b, use
um único comando para extrair C13 de forma causal e aplicar B2c-v1. O comando
aceita registros sem `observed_mm_15min` e `is_observed`; portanto, não depende
de chuva futura. Ele grava o B2b enriquecido, B2c e um resumo com hashes.

```bash
PYTHONPATH=src python -u -m nowcasting.cli.run_b2c_shadow \
  --b2b-records <previsoes-b2b.parquet> \
  --model outputs/models/B2c-v1.json \
  --dataset-root <raiz-do-dataset-operacional> \
  --mapping configs/mapeamento_pixel_estacao_alertario_historical_v1.csv \
  --mapping-height-orig 654 --mapping-width-orig 656 \
  --goes-subdirectory goes19 \
  --history-frames 5 --neighborhood-radius 2 \
  --output-dir outputs/shadow/<timestamp-utc>
```

O produtor B2b e a materialização operacional de radar/GOES ainda são
responsabilidades anteriores a esse comando. Enquanto não houver um fluxo
contínuo auditado desses insumos, esta etapa deve permanecer em *shadow mode*.

### Produtor B2b de uma janela

`nowcasting.cli.infer_b2b_shadow` materializa o contrato imediatamente anterior
ao pipeline acima. Recebe um NPY `uint8` de cinco frames RGB
`[tempo, altura, largura, 3]` e um NPZ de mesmo contexto temporal com `log1p`,
`mask` e `station_ids` para as leituras das estações. O instante informado é o
fim do quinto frame. Não há campos de alvo na entrada ou na saída.

```bash
PYTHONPATH=src python -u -m nowcasting.cli.infer_b2b_shadow \
  --frames-rgb <cinco-frames-radar.npy> \
  --station-history <historico-estacoes.npz> \
  --input-timestamp <timestamp-utc-do-ultimo-frame> \
  --ridge-readouts outputs/experiments/B2b-2026-confirmation-v4-fixed-a10-w06/ridge_readouts.joblib \
  --configuration outputs/experiments/B2b-2026-confirmation-v4-fixed-a10-w06/configuration.json \
  --mapping configs/mapeamento_pixel_estacao_alertario_historical_v1.csv \
  --mapping-height-orig 654 --mapping-width-orig 656 \
  --output outputs/shadow/<timestamp-utc>/B2b.parquet \
  --summary outputs/shadow/<timestamp-utc>/B2b-summary.json
```

O `joblib` deve ser tratado como artefato local confiável e acompanhado do
`configuration.json` correspondente. O CLI recusa configurações que não sejam
as fixas de B2b (`alpha=10`, peso de fluxo `0,6`) e também recusa divergência
na ordem das 33 estações.

### Materialização causal dos insumos

No host que recebe PNGs do radar e Parquets recentes do AlertaRio, a etapa
anterior é `nowcasting.cli.materialize_b2b_shadow_inputs`. Ela interpreta o
horário do nome de cada PNG conforme o contrato de captura, exige ao menos seis
capturas por janela de 15 minutos e recusa a execução se qualquer uma das cinco
janelas estiver incompleta. Para cada frame de radar `t`, busca somente o
`m15` encerrado em `t+15` minutos, conforme o offset histórico de `-15`
minutos entre fim da acumulação e início da janela de radar.

```bash
PYTHONPATH=src python -u -m nowcasting.cli.materialize_b2b_shadow_inputs \
  --capture-root <diretorio-pngs-radar> \
  --capture-config configs/radar_sumare_historical_audited_v1.json \
  --alertario-root <diretorio-parquets-alertario> \
  --mapping configs/mapeamento_pixel_estacao_alertario_historical_v1.csv \
  --mapping-height-orig 654 --mapping-width-orig 656 \
  --input-end-utc <fim-utc-do-quinto-frame> \
  --output-dir outputs/shadow/<timestamp-utc>/inputs
```

As saídas `frames_rgb.npy` e `station_history.npz` são consumidas diretamente
por `infer_b2b_shadow`. Em seguida, o `B2b.parquet` alimenta
`run_b2c_shadow`. A workstation02 conserva os produtos processados, não os
PNGs brutos; por isso, a aquisição/materialização deve executar no host de
coleta ou receber um recorte de capturas para auditoria.

## Confirmação em um ano posterior

Quando o ano confirmatório for publicado em uma nova raiz de dataset (por
exemplo, a V4 de 2025), não copie todos os anos históricos para o host de
avaliação. `nowcasting.cli.evaluate_optical_flow_blend` aceita
`--test-dataset-root`: treino e validação permanecem na raiz V3 congelada,
enquanto apenas o ano novo é lido da nova raiz. A geometria, o mapeamento de
estações e os contratos temporais das duas raízes devem ser auditados antes da
execução.
