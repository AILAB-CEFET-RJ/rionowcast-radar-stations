# Transição GOES-16 para GOES-19

O GOES-16 é a fonte histórica do experimento. O GOES-19 passou a atuar como
GOES-East em abril de 2025. Portanto, os produtos não devem ser mesclados em
um mesmo diretório nem tratados como equivalentes sem auditoria.

O contrato `configs/goes19_abi_c13_audited_v1.json` usa o bucket público
`noaa-goes19`, seleciona apenas cenas `G19` e grava os resultados em
`year=<ano>/goes19/`. A seleção continua estritamente causal: a cena escolhida
é a mais recente cujo término seja anterior ou igual ao início da janela de
radar. Metadados e manifesto registram satélite, configuração, grade e tempos
de origem.

## Procedimento inicial para 2025

Execute primeiro um recorte curto após a transição. Não use `--overwrite` e
não modifique o contrato durante uma execução retomável.

```bash
dataset=data/datasets/radar_sumare_2012_2026_15min_128_audited_v4
PYTHONPATH=src python -u -m nowcasting.cli.stream_goes16_memmaps \
  --dataset-root "$dataset" \
  --goes-config configs/goes19_abi_c13_audited_v1.json \
  --radar-config configs/radar_sumare_historical_audited_v1.json \
  --year-start 2025 --year-end 2025 \
  --start-date 2025-04-08 --end-date 2025-04-10 \
  --download-workers 4 --checkpoint-interval 25

PYTHONPATH=src python -u -m nowcasting.cli.audit_goes16 \
  --dataset-root "$dataset" --year-start 2025 --year-end 2025 \
  --goes-subdirectory goes19 \
  --output-dir outputs/analysis/goes19/c13_2025_smoke
```

O smoke só é aprovado se `causality_errors` for zero e se a cobertura e a
reprojeção forem inspecionadas. Como o intervalo faz parte do contrato de uma
execução retomável, o processamento anual deve ser iniciado como uma execução
nova, com `--start-date 2025-04-08 --end-date 2025-12-31`; `--resume` só pode
ser usado para retomar exatamente esse mesmo escopo. Antes de iniciar o anual,
preserve o artefato publicado pelo smoke sem apagá-lo:

```bash
mv "$dataset/year=2025/goes19" "$dataset/year=2025/goes19-smoke"
```

Só então execute o contrato anual para produzir um novo
`year=2025/goes19/`. O diretório `goes19-smoke/` deve permanecer somente como
evidência do teste; consumidores de C13 devem usar o diretório final `goes19/`.

## Condição antes de usar B2c após abril de 2025

Antes de anexar C13 do GOES-19 ao B2c, gere o GOES-19 num intervalo anterior
à transição em um diretório exclusivo, para obter cenas co-temporais com
GOES-16. Compare então os campos reprojetados:

```bash
PYTHONPATH=src python -u scripts/analysis/compare_goes_c13_sources.py \
  --dataset-root "$dataset" --year 2025 \
  --left-subdirectory goes16 --right-subdirectory goes19_overlap \
  --output-dir outputs/analysis/goes19/goes16_goes19_overlap_2025
```

A auditoria reporta distribuição global, diferenças pixel a pixel, correlação,
grade e normalização. Ela decide se o modelo treinado em GOES-16 pode usar
GOES-19 diretamente ou se exige recalibração/ajuste fino. Até essa decisão, a
confirmação B2c de 2025 permanece restrita aos frames GOES-16 causais
anteriores à transição.

Com a compatibilidade aprovada, o diagnóstico B2c pode trocar de fonte no
instante de entrada da previsão, sem usar uma janela de histórico que atravesse
a transição. Por exemplo, para o teste de 2025:

```bash
PYTHONPATH=src python -u scripts/analysis/analyze_b2b_goes_residuals.py \
  --forecast outputs/evaluation_records/B2-audited-v4-confirmation/test/B2b-2025.parquet \
  --dataset-root "$dataset" \
  --mapping configs/mapeamento_pixel_estacao_alertario_historical_v1.csv \
  --mapping-height-orig 654 --mapping-width-orig 656 \
  --history-frames 5 --neighborhood-radius 2 \
  --goes-subdirectory goes16 \
  --goes-subdirectory-after goes19 \
  --goes-transition-utc 2025-04-08T00:00:00Z \
  --output-dir outputs/analysis/goes19/b2c_confirmation_2025_mixed_source
```

O resultado deve registrar `goes_subdirectory_used` por previsão, para que a
avaliação posterior possa estratificar o desempenho de B2c por fonte.
