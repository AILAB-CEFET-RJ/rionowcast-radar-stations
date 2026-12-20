# B2d: resultado de seleção não positivo

## Decisão

B2d não avança para confirmação em 2023--2026. A seleção foi feita somente
em 2022, com treino nos registros OOF de 2018--2021, conforme o protocolo
[`B2D_CORRETOR_GOES_NAO_LINEAR.md`](B2D_CORRETOR_GOES_NAO_LINEAR.md).

O melhor candidato B2d foi uma árvore de gradiente por horizonte com
`max_leaf_nodes=3`, `l2_regularization=1` e escala residual 1. Ele não
superou o controle linear B2c na validação e piorou nos dois horizontes em que
a correção pode atuar. Portanto, os resultados de 2025 e 2026 não foram
abertos nem usados para qualquer decisão B2d.

## Comparação de validação: 2022

| Métrica | B2c linear | B2d não linear | B2d − B2c |
| --- | ---: | ---: | ---: |
| MAE global | 0,064556 | 0,064567 | +0,000011 |
| MAE T+60 | 0,068734 | 0,068756 | +0,000021 |
| MAE T+75 | 0,069875 | 0,069909 | +0,000035 |

T+15, T+30 e T+45 são idênticos por construção, pois ambos os corretores
preservam B2b fora do gate. A escala zero teve MAE `0,065901`, portanto o
sinal satelital condicional continua preferível à ausência de correção; o que
os dados não sustentam é ampliar a não linearidade além da Ridge de B2c.

## Interpretação

O resultado reforça que a evidência atual é localizada e de baixa
complexidade: atributos C13 causais ajudam a calibrar B2b em previsões
distantes já chuvosas, mas as interações rasas testadas não fornecem ganho
adicional. Não é justificado, com base nessa seleção, escalar para uma cabeça
neural ou reabrir a fusão precoce de GOES na STConvS2S.

O artefato de seleção permanece em
`outputs/analysis/evaluation/B2d-goes/selection_2022.json` na workstation02.
