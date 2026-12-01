# Diagnóstico B2b + GOES-16 C13

Este diagnóstico testa uma condição necessária para um corretor multimodal:
as características C13 estritamente causais devem estar associadas ao resíduo
da baseline B2b (fluxo óptico RGB mais persistência de estação). Ele não treina
um modelo novo, não seleciona hiperparâmetros e não prova ganho preditivo.

Para cada previsão B2b, o script recupera as cinco cenas C13 cujo último frame
coincide com o último frame de entrada da previsão. Assim, para uma previsão de
horizonte $h$, usa somente a informação disponível em $t$, e nunca o alvo em
$t+h$. São extraídas, em uma vizinhança da estação: média e mínimo C13 no
último frame, média histórica, diferença último--primeiro frame e tendência
linear causal. Registros com qualquer uma das cinco cenas indisponível são
marcados e excluídos da associação; esse é exatamente o filtro que um futuro
controle sem C13 deve reproduzir.

## Execução exploratória em 2022

```bash
cd ~/ailab/rionowcast-radar-stations
conda activate ailab

PYTHONPATH=src python scripts/analysis/analyze_b2b_goes_residuals.py \
  --forecast outputs/evaluation_records/B2-audited-v3/validation/B2b.parquet \
  --dataset-root data/datasets/radar_sumare_2012_2024_15min_128_audited_v3 \
  --mapping configs/mapeamento_pixel_estacao_alertario_historical_v1.csv \
  --mapping-height-orig 654 --mapping-width-orig 656 \
  --history-frames 5 --neighborhood-radius 2 \
  --output-dir outputs/analysis/goes16/b2b_residual_diagnostic_2022
```

O sinal de interesse é a correlação de Spearman entre cada feature e
`residual_log1p`, em `summary.json`. Resíduo positivo significa que B2b
subestimou a chuva. O resultado deve ser lido como diagnóstico exploratório,
pois 2022 já foi usado em decisões anteriores.

Um corretor futuro só deve ser considerado se esse sinal se repetir em cortes
temporais independentes e se for comparado a um controle sem C13 na mesma
interseção de cenas GOES causais.
