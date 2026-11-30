# Relatório exploratório: possíveis explicações para o resultado não positivo de A1

## Conclusão

A1-attn foi selecionada corretamente segundo o protocolo de 2022, mas não demonstrou ganho reproduzível em 2023--2024. A explicação mais compatível com o conjunto de evidências é a combinação de seleção otimista em um único ano, alta variância entre seeds e limitação do mecanismo de atenção implementado. Há mudança de distribuição, sobretudo na cauda de chuva, mas ela não basta para explicar o resultado: a padronização do teste para o perfil de 2022 não recuperou uma superioridade estável de A1.

As análises feitas após abrir 2023--2024 são exploratórias. Elas não devem orientar uma nova seleção arquitetural usando o mesmo teste.

## Evidência observada

### Validação de 2022

| Variante | Média de `best_val_loss` | Resultado frente a A1 |
|---|---:|---|
| A0 | 0,0029467 | A1 venceu nas três seeds |
| A0-cap | 0,0029366 | A1 venceu em duas seeds |
| A1-attn | 0,0029326 | selecionada para teste |

A margem média de A1 sobre A0-cap foi apenas 0,13%. Assim, a passagem para teste obedecia ao critério pré-definido, mas a vantagem sobre o controle de capacidade já era pequena.

### Teste de 2023--2024

Contra A0, A1 teve RMSE significativamente pior nas seeds 1000 e 1002 no bootstrap pareado por dia; a seed 1001 foi indistinguível. Contra A0-cap, a seed 1001 favoreceu A1, mas a seed 1002 a desfavoreceu claramente. Portanto, a direção do efeito depende da seed.

### Distribuição das janelas avaliadas

| Indicador | Validação 2022 | Teste 2023--2024 |
|---|---:|---:|
| Observações zero | 92,554% | 92,815% |
| Chuva >= 1,25 mm/15 min | 1,203% | 1,121% |
| Chuva >= 6,25 mm/15 min | 0,132% | 0,148% |
| Chuva >= 12,5 mm/15 min | 0,027% | 0,041% |
| Quantil 99% da chuva positiva | 8,4 | 9,6 |
| Quantil 99,9% da chuva positiva | 17,2 | 21,2 |
| Quantil 99% da fração de eco | 0,68 | 0,84 |

O teste é ligeiramente mais seco no regime comum, mas tem cauda mais pesada. A degradação média de RMSE de A1 frente a A0 também foi maior em 2023 (+0,00855) que em 2024 (+0,00270).

### Padronização para 2022

As previsões de teste foram ponderadas para reproduzir a composição de 2022 em mês, horizonte, estação e faixa de eco. Houve sobreposição para 97,2% dos estratos de validação e tamanho amostral efetivo de aproximadamente 1,39 milhão. Valores negativos favorecem A1.

| Seed | Comparação | Delta RMSE padronizado | IC 95% |
|---:|---|---:|---|
| 1000 | A1 - A0 | +0,0142 | [+0,0026; +0,0325] |
| 1001 | A1 - A0 | -0,0006 | [-0,0040; +0,0028] |
| 1002 | A1 - A0 | +0,0081 | [+0,0019; +0,0152] |
| 1000 | A1 - A0-cap | +0,0065 | [-0,0031; +0,0198] |
| 1001 | A1 - A0-cap | -0,0201 | [-0,0300; -0,0117] |
| 1002 | A1 - A0-cap | +0,0248 | [+0,0131; +0,0412] |

A padronização não recuperou ganho robusto. Logo, o shift das covariáveis observáveis não é explicação suficiente.

## Explicações possíveis

### 1. Seleção otimista em um único ano

Esta é a hipótese com apoio mais direto. A arquitetura foi escolhida em um único ano, por uma margem pequena contra A0-cap, e o sinal se inverteu entre seeds no teste. Um ano pode conter uma combinação particular de eventos e cobertura que favoreça a variante por acaso.

A interpretação adequada não é que atenção nunca ajuda, mas que o ganho da A1 não foi demonstrado como estável neste protocolo.

### 2. A1 não representa deslocamento espacial

A1 faz autoatenção temporal independentemente em cada célula e sobre apenas cinco estados temporais latentes. Não existe atenção entre células. Como o nowcasting depende do deslocamento espacial de núcleos de chuva, o mecanismo não pode buscar diretamente informação em uma célula vizinha que se moverá para a estação; depende do bloco espacial convolucional anterior para isso.

Além disso, os cinco vetores de consulta são produzidos antes do gerador temporal. Os horizontes futuros são gerados depois. Portanto, o condicionamento ao horizonte é indireto, não uma cross-attention explícita entre tokens de saída futura e memória de entrada.

### 3. O bloco foi ativado, mas o caminho residual pode ser fraco

A hipótese de bloco completamente morto é improvável. A escala residual `gamma`, inicializada em zero, terminou em -0,00740, +0,00664 e +0,00497 nas seeds 1000, 1001 e 1002. As consultas aprendidas também se afastaram substancialmente da inicialização normal de desvio 0,02.

Ainda assim, a contribuição é \(z + \gamma\,\mathrm{MHA}(\cdot)\). Não foi medida a razão entre a norma da correção e a norma de \(z\) durante inferência. Uma escala pequena pode limitar o efeito funcional. Além disso, com `gamma=0`, os pesos internos da atenção não recebem gradiente direto na primeira atualização, pois sua saída é multiplicada por essa escala.

### 4. Objetivo global dominado por casos fracos

Mais de 92% dos alvos observados são zero. A perda Huber mascarada otimiza o erro contínuo agregado, enquanto eventos fortes são raros. Descritivamente, A1 mostrou melhora média contra A0-cap na faixa forte (6,25--12,5 mm/15 min), mas o RMSE global contra A0 piorou principalmente na enorme massa de casos fracos e, em parte, moderados.

Isso sugere um possível desalinhamento entre uma vantagem localizada da atenção e o objetivo global. Não justifica escolher uma nova métrica com base neste teste; justifica pré-registrar, em trabalho futuro, se a prioridade é erro global ou chuva intensa.

### 5. Shift de intensidade e eco de radar

A cauda de chuva e os ecos mais altos são maiores no teste, e 2023 é mais desfavorável para A1. Isso torna o shift um fator plausível. Porém, os PSI calculados para mês (0,0561), intensidade em quatro faixas (0,00016) e eco (0,00252) são modestos nessas discretizações, e a padronização por mês, horizonte, estação e eco não restaurou o ganho.

O shift parece contribuir, especialmente em eventos raros, mas não é a causa principal estabelecida.

### 6. Controle de capacidade não controla toda a dinâmica de otimização

A0-cap controla bem o orçamento de parâmetros e descarta a explicação simples de que A1 ganha só por ter mais capacidade. Mas MHA, LayerNorm e conexões residuais têm dinâmica de otimização diferente de um bloco convolucional \(C \rightarrow 2C \rightarrow C\). O resultado negativo permite concluir que esta A1 não demonstrou vantagem prática sobre capacidade adicional comparável; não permite descartar toda forma de atenção temporal.

### 7. Cobertura, representação e implementação

Os testes existentes cobrem forma, orçamento, inicialização-identidade, gradiente de `gamma` e integração com a CLI, sem evidência de falha funcional. Ainda assim, convém auditar a contribuição funcional real do bloco: pesos de atenção, entropia, diagonalidade e razão de norma da correção residual. Também deve ser mantida a limitação de que as entradas são PNGs RGB auditados, não refletividade física calibrada.

## Próximos experimentos recomendados

1. Medir, sem retreinar, \(\|\gamma\,\mathrm{MHA}\|/\|z\|\) e os pesos de atenção em subconjunto fixo de validação e teste.
2. Repetir seleção em múltiplas janelas cronológicas internas de 2012--2022, sem reutilizar 2023--2024 para decisão.
3. Pré-registrar uma ablation com consultas associadas explicitamente aos horizontes de saída e novo controle de orçamento.
4. Formular separadamente a hipótese de atenção espacial ou espaço-temporal local se o objetivo for capturar advecção.
5. Definir antes de um novo holdout se o alvo é erro global ou desempenho em chuva forte; ajustar loss/amostragem apenas junto a controles equivalentes.

## Artefatos

- Bootstraps originais: `outputs/analysis/evaluation/A1-vs-A0-bootstrap-2023-2024/` e `A1-vs-A0-cap-bootstrap-2023-2024/` na workstation02.
- Diagnóstico de shift: `outputs/analysis/evaluation/A1-distribution-shift-2022-vs-2023-2024/` na workstation02.
- Script: `scripts/analysis/analyze_a1_distribution_shift.py`.
