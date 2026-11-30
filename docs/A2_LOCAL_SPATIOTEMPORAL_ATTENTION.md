# A2: Atenção Espaço-Temporal Local

## Hipótese

A1 escolhe como combinar os cinco estados temporais de uma mesma célula. Isso
não representa diretamente a advecção: a informação que chegará a uma célula
no futuro pode estar, no presente, em uma célula vizinha. A2 testa a hipótese
de que uma memória espaço-temporal local, condicionada à posição relativa,
melhora a correção residual da persistência, especialmente em horizontes mais
longos e eventos de chuva moderada a intensa.

## Arquitetura

`--model stconvs2s-c-local-attn` insere o adaptador A2 entre o bloco espacial e
o gerador temporal da STConvS2S-C. Para cada célula e token temporal, a query
vem do vetor normalizado da própria célula. Keys e values são todos os vetores
em uma vizinhança `5 x 5` dessa célula, nos cinco instantes de entrada:

```text
q_t(p) = LN(z_t(p)) + e_t
m_{tau, dx, dy}(p) = LN(z_tau(p + (dx, dy)))
A_{t,tau,dx,dy} = q_t(p)^T m_{tau,dx,dy}(p) / sqrt(C) + b_{tau-t,dx,dy}
z_A2 = z + gamma * MHA(q, m, m; A)
```

O viés aprendido `b_{Delta t,Delta x,Delta y}` codifica diretamente a posição
relativa entre query e memória. Logo, o mecanismo distingue origem temporal e
deslocamento espacial sem depender de posições temporais absolutas. A atenção
é local, não global: cada query consulta `5 x 5 x 5 = 125` tokens, e não toda a
grade. Para não materializar todas as janelas da grade de uma vez, a
implementação processa faixas de oito linhas; isso não muda o resultado da
atenção. Nas bordas, a memória usa preenchimento por zero, consistente com a
convenção das convoluções da arquitetura.

`gamma` começa em zero. Por isso, com a mesma seed, os parâmetros compartilhados
de A0 e A2 têm a mesma inicialização e as duas variantes produzem a mesma saída
antes da primeira atualização. A escala residual, contudo, recebe gradiente já
no primeiro passo.

## Orçamento de parâmetros

Para `C` canais, comprimento temporal `T` e janela espacial `W`, A2 adiciona

```text
4 C^2 + (6 + T) C + (2T - 1) W^2 + 1
```

parâmetros: projeções da MHA, LayerNorm, consultas temporais, viés de posições
relativas e a escala residual. No protocolo com `C=32`, `T=5` e `W=5`, isso
corresponde a 4.674 parâmetros adicionais a A0. Esse orçamento é
maior que o do A0-cap existente (4.257); portanto, A0-cap é uma referência
útil, mas não um controle de capacidade estritamente pareado para A2. Antes de
uma conclusão causal sobre atenção, deve-se introduzir um controle sem atenção
com os mesmos 4.674 parâmetros adicionais.

## Critério experimental

O treino deve manter os mesmos dados, loss, particionamento, seeds e regras de
seleção usados em A0/A1. O teste de 2023--2024 já foi consultado durante a
análise de A1; logo, qualquer novo resultado nele é exploratório. A confirmação
de A2 requer uma partição temporal ainda não usada para decisões de arquitetura.

Além da loss global, registrar métricas mascaradas por horizonte, intensidade e
evento. A previsão principal de H1 é ganho mais claro para 45--75 minutos e
chuva moderada/forte, não necessariamente uma redução grande da média dominada
por zeros.

## Execução inicial

```bash
PYTHONPATH=src python -u -m nowcasting.cli.train \
  --dataset-root data/datasets/radar_sumare_2012_2024_15min_128_audited_v3 \
  --train-years 2012-2021 --val-years 2022 --test-years 2023-2024 \
  --target-source alertario --crop-stations --crop-margin-pixels 20 \
  --station-mapping configs/mapeamento_pixel_estacao_alertario_historical_v1.csv \
  --mapping-height-orig 654 --mapping-width-orig 656 \
  --input-stations --forecast-formulation residual-persistence \
  --model stconvs2s-c-local-attn \
  --batch-size 2 --epochs 30 --patience 10 --step 5 --stride 5 \
  --workers 2 --persistent-workers --loss masked-huber --cuda 0 \
  --seed 1000 --skip-test --run-name A2-local-attn-selection-seed-1000
```

Primeiro, executar um smoke test de uma época e registrar tempo por época e
pico de memória. A2 cria uma memória de 125 tokens por consulta e pode custar
mais que A1; esse custo deve entrar na decisão experimental.
