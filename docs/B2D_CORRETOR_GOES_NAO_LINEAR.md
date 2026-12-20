# B2d: corretor residual não linear B2b + GOES C13

## Pergunta

O B2c mostrou que atributos locais e causais de C13 melhoram B2b de modo
reproduzível, mas sua correção é linear. B2d testa uma pergunta estritamente
posterior: uma função não linear de baixa capacidade explica uma parcela
adicional desse sinal, sem mudar os dados, o gate ou os horizontes em que o
satélite pode atuar?

B2d não é uma nova variante da STConvS2S. É uma etapa intermediária e
deliberadamente controlada: antes de aumentar muito a capacidade de um modelo
espaço-temporal multimodal, verificamos se a não linearidade do corretor local
é sustentada pelos dados.

## Hipótese e controles

A hipótese é que a relação entre o resíduo de B2b e C13 depende de interações,
por exemplo entre a intensidade prevista por B2b, o resfriamento de C13 e o
horizonte. B2d usa exatamente o mesmo subconjunto operacional de B2c:

- previsão B2b maior que `1 mm/15 min`;
- somente T+60 e T+75;
- cinco cenas C13 completas até o último instante de entrada;
- os seis atributos de B2c: `log1p(B2b)`, média e mínimo C13 final, média
  histórica, diferença final--inicial e tendência C13.

Fora desse gate, a previsão é bit a bit a de B2b. Portanto, uma diferença
entre B2c e B2d não pode ser atribuída a maior cobertura, a informação futura
ou à troca de atributos.

O controle principal é B2c, a Ridge linear já congelada. B2b é a alternativa
de correção zero. B2d ajustará um
`HistGradientBoostingRegressor` independente por horizonte, limitado a árvores
rasas e folhas grandes; essa escolha representa interações não lineares sem
introduzir uma rede profunda, mapa espacial ou dados novos.

## Protocolo temporal

| Papel | Período | Uso permitido |
| --- | --- | --- |
| Treino | OOF de 2018--2021 | Ajustar B2d por horizonte |
| Seleção | 2022 | Escolher capacidade e escala da correção |
| Exploração histórica | 2023--2024 | Apenas comparação já conhecida |
| Confirmação | 2025 e janeiro--junho de 2026 | Aplicar configuração congelada, sem nova escolha |

O OOF é obrigatório: os resíduos de B2b usados no treino devem provir de
previsões fora da amostra. Nenhum registro posterior a 2021 pode entrar no
ajuste de B2d; nenhum parâmetro pode ser escolhido olhando 2023--2026.

## Orçamento e seleção

A busca inicial deve ser pequena e registrada integralmente:

- `max_leaf_nodes`: 3 ou 7;
- `l2_regularization`: 0,1 ou 1;
- `learning_rate=0,05`, `max_iter=200`, `min_samples_leaf=1000` e
  `random_state=1000` fixos;
- escala residual: 0, 0,5 ou 1.

A seleção minimiza MAE global de 2022; em empate, prefere menor número de
folhas, maior regularização e menor escala. A escala zero é uma candidata
obrigatória. Para avançar à confirmação, B2d deve superar simultaneamente B2b
e B2c na MAE global de validação e não piorar MAE em nenhum dos horizontes
T+60/T+75.

As métricas finais devem ser as mesmas de B2c: erro contínuo global e por
horizonte, bootstrap pareado por tempo e CSI calibrado nos limiares já
congelados. Não serão criados novos limiares de alerta para favorecer B2d.

## Critério de decisão

Se B2d não superar B2c em 2022, concluiremos que a evidência disponível
sustenta o corretor linear, e não ampliaremos a complexidade. Se superar B2c
e se confirmar prospectivamente, o resultado justifica um experimento posterior
de integração multimodal treinável na STConvS2S, usando a mesma hipótese de
condicionamento tardio e seletivo.
