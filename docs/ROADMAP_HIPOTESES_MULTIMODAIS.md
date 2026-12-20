# Roadmap de hipóteses físicas para nowcasting multimodal

## Propósito

Este roadmap organiza as próximas investigações sobre fontes adicionais de
informação para nowcasting. A regra central é não acrescentar canais ao modelo
indiscriminadamente: cada fonte deve corresponder a uma hipótese física,
variáveis causalmente disponíveis e um critério explícito de avanço ou parada.

## Ponto de partida

- **B2b** é a referência de persistência das estações com advecção estimada
  pelo radar.
- **B2c** é o resultado positivo atual: correção residual linear, causal e
  condicionada, com C13 do GOES. O ganho concentra-se em T+60 e T+75, quando
  B2b já prevê chuva.
- **B2d** não extraiu ganho adicional das mesmas variáveis de C13 com um
  corretor não linear de baixa capacidade na seleção de 2022; a linha foi
  interrompida antes dos anos de teste.
- Fusão direta de vários canais GOES na STConvS2S já não produziu ganho
  robusto e não deve ser repetida sem uma hipótese física nova.

Assim, B2c é o controle multimodal a ser superado: não basta melhorar B2b;
uma nova proposta deve demonstrar sinal que B2c não capture.

## Regras do programa experimental

1. Entradas devem estar disponíveis no instante da previsão; não são aceitos
   dados futuros nem produtos que incorporem observações posteriores.
2. Calibradores usam OOF em 2018--2021 e seleção exclusivamente em 2022.
   Os anos 2023--2024 são teste exploratório e 2025--2026 são confirmação
   temporal independente.
3. Toda comparação usa B2b e B2c, as mesmas linhas válidas, máscaras,
   horizontes e bootstrap pareado.
4. O primeiro teste de cada ideia deve ser pequeno e interpretável. Fusão
   profunda precoce só volta a ser considerada após evidência robusta de sinal
   complementar.
5. Reportar MAE/RMSE globais, por horizonte, intensidade e evento. Para
   alertas, usar CSI, POD, FAR e Brier score, com limiares congelados antes do
   teste.

## P1 --- Relâmpagos GLM

**Hipótese.** Densidade e crescimento recente de relâmpagos indicam convecção
profunda, podendo antecipar intensificação e chuva forte quando C13 não
distingue células em maturação das que se dissipam.

**Primeiro teste.** Atributos causais locais: contagem/densidade de flashes
nos últimos 5, 15 e 30 min, tendência, tempo desde o último flash e versões
advectadas. Testá-los como corretor de B2b/B2c, inicialmente em T+60/T+75 e
na probabilidade de exceder limiares de chuva.

**Avançar se.** Em 2022 houver ganho consistente sobre B2c para evento de
chuva forte, sem degradação material de FAR ou do erro global. Só então avaliar
2023--2026.

**Riscos.** Cobertura, paralaxe/geolocalização, latência, baixa atividade
elétrica em chuva estratiforme e viés para convecção eletricamente ativa.

## P2 --- Atributos físicos derivados de múltiplos canais GOES

**Hipótese.** C13 mede sobretudo temperatura de brilho do topo de nuvem;
diferenças entre bandas podem carregar informação sobre altitude, espessura,
vapor d'água e microfísica. Atributos físicos podem ser mais úteis que
concatenar imagens brutas.

**Primeiro teste.** Auditar C08, C09, C13, C14 e C15 e derivar, em vizinhança
causal, diferenças como C13--C15 e C13--C14, relações com vapor d'água e
resfriamento/curvatura em 5--10 min. Aplicar corretor de baixa capacidade com
o gate de B2c.

**Avançar se.** O melhor conjunto superar B2c de maneira pareada em 2022,
sobretudo em T+60/T+75; ganho em um mês, seed ou limiar isolado não basta.

**Riscos.** Cobertura desigual, efeitos de superfície, colinearidade com C13
e proliferação de atributos sem mecanismo verificável.

## P3 --- Movimento diferencial radar--satélite

**Hipótese.** Radar observa hidrometeoros; infravermelho observa topo de
nuvem. Com inclinação vertical, cisalhamento ou crescimento, os campos podem
ter vetores de movimento distintos, explicando erro de advecção de B2b.

**Primeiro teste.** Estimar movimento de radar e C13, sua diferença,
convergência e coerência temporal. Antes de treinar, verificar associação
estável desses atributos com o resíduo de B2b por horizonte e tipo de evento.

**Avançar se.** A associação aparecer em OOF e 2022, com cobertura suficiente
e sem depender de poucos eventos extremos.

**Riscos.** Paralaxe, escalas espaciais distintas, fluxo óptico ruidoso e
custo computacional.

## P4 --- Ambiente termodinâmico e vento em altitude

**Hipótese.** Vento, cisalhamento, umidade, instabilidade e água precipitável
condicionam deslocamento, crescimento e eficiência de precipitação; podem
identificar quando uma extrapolação observacional falhará.

**Primeiro teste.** Diagnóstico retrospectivo com vento, CAPE, umidade relativa
e água precipitável. Qualquer proposta operacional deve substituir ERA5 por
previsão disponível no instante inicial. Testar atributos agregados em corretor
condicional pequeno.

**Avançar se.** O sinal sobreviver à troca da reanálise por fonte causal e
superar B2c na seleção e nos testes temporais.

**Riscos.** Vazamento temporal por reanálise, resolução insuficiente, latência
e diferença entre diagnóstico retrospectivo e operação.

## P5 --- Incerteza e previsão probabilística

**Hipótese.** Satélite ou relâmpagos podem informar risco/variância mesmo sem
reduzir muito o erro médio. O ganho pode estar em probabilidade de exceder
limiares e em calibração de alertas.

**Primeiro teste.** Modelar probabilidade de excedência ou quantis do resíduo
de B2b/B2c condicionados a atributos satelitais. Avaliar Brier score,
confiabilidade, PR-AUC, CSI, POD e FAR com decisão congelada em 2022.

**Avançar se.** Melhorar calibração e habilidade de detecção em 2022 e manter
o resultado no teste, sem retunar limiares após consultar o teste.

**Riscos.** Raridade de eventos intensos, desbalanceamento, redução aparente
de FAR por supressão de alertas e mudança de prevalência entre anos.

## P6 --- Observações meteorológicas de superfície

**Hipótese.** Temperatura, pressão, umidade, vento e rajada podem caracterizar
convergência local e ambiente favorável à manutenção/deslocamento de células.

**Primeiro teste.** Inventariar cobertura, continuidade e latência. Testar
tendências causais apenas onde haja cobertura adequada, separando estações de
entrada e de alvo.

**Avançar se.** O ganho se reproduzir fora das estações de entrada, sem indício
de vazamento espacial.

**Riscos.** Falhas e heterogeneidade de sensores, representatividade local e
contaminação entre entrada e alvo.

## Linha estratégica --- produtos físicos nativos do radar

Caso estejam disponíveis, refletividade calibrada, velocidade Doppler e
variáveis polarimétricas merecem prioridade alta. Elas observam diretamente
hidrometeoros e dinâmica de precipitação; a entrada RGB histórica atual não
preserva toda essa informação. A primeira ação é inventariar disponibilidade,
calibração, geometria e continuidade, sem tentar inferir tais grandezas a
partir das cores.

## Ordem e decisões vigentes

1. GLM: melhor prioridade para convecção e alertas de chuva intensa.
2. Atributos GOES derivados: reutilizam a infraestrutura e testam uma hipótese
   física mais específica que fusão de imagens brutas.
3. Movimento radar--satélite: diagnóstico antes de qualquer corretor.
4. Ambiente meteorológico: primeiro retrospectivo, depois causalmente viável.
5. Incerteza/probabilidade e superfície: linhas complementares para alertas
   locais.

Até surgir sinal adicional robusto, mantêm-se as decisões: B2c é o resultado
satelital principal; B2d não será ampliado; e a fusão precoce de GOES na
STConvS2S não será reiniciada. Este arquivo deve ser atualizado após cada
decisão de avanço ou encerramento, registrando a evidência e seus artefatos.

## Registro de decisões e avanços

### 2026-12-20 --- P1 / GLM --- preparação da auditoria causal

- **Pergunta:** o histórico local de relâmpagos acrescenta informação para
  previsão de chuva intensa além de B2c?
- **Decisão de fonte:** usar o produto público NOAA `GLM-L2-LCFA`, inicialmente
  do GOES-16. Ele contém eventos, grupos e flashes; a primeira hipótese usará
  flashes, que representam descargas agregadas no produto de nível 2.
- **Evidência técnica:** uma amostra pública confirmou arquivos LCFA de 20 s,
  timestamps de aquisição no nome do arquivo e as variáveis `flash_lat`,
  `flash_lon`, tempos de primeiro/último evento e `flash_energy`.
- **Artefatos:** contrato
  `configs/goes16_glm_lcfa_audited_v1.json`, parser causal em
  `src/nowcasting/glm.py` e auditor
  `nowcasting.cli.audit_glm_lcfa`.
- **Decisão metodológica:** antes de baixar ou agregar flashes, medir para
  cada timestamp do radar se há cobertura contínua, estritamente passada, nas
  janelas de 5, 15 e 30 minutos. Cobertura e causalidade são pré-requisitos
  para construir atributos ou avaliar habilidade preditiva.
- **Próximo passo:** executar o smoke test de um dia na workstation02 e revisar
  `summary.json` e `coverage.csv`; nenhum modelo será treinado nesta etapa.

### 2026-12-20 --- P1 / GLM --- smoke test causal aprovado

- **Ação:** auditoria de todos os 96 timestamps de radar de 2022-01-01 na
  workstation02, contra o dataset V3, para janelas históricas de 5, 15 e 30
  minutos.
- **Evidência:** cada uma das três janelas teve 96/96 timestamps completos
  (100%) e zero violações de causalidade.
- **Artefato:**
  `outputs/analysis/glm/p1_coverage_smoke_2022-01-01_v2/summary.json` na
  workstation02; contrato `goes16_glm_lcfa_audited_v1`.
- **Decisão:** avançar para uma auditoria em evento chuvoso. O teste de
  cobertura foi deliberadamente técnico e o dia escolhido não teve chuva
  forte; 2022-04-01 será o próximo candidato, pois contém 238 observações
  fortes ($\geq 6{,}25$ mm/15 min), 105 extremas ($\geq 12{,}5$ mm/15 min) e
  máximo observado de 43,0 mm/15 min.
- **Próximo passo:** repetir a auditoria nesse dia e, se aprovada, definir a
  extração causal de atributos de flashes para um piloto de eventos.

### 2026-12-20 --- P1 / GLM --- cobertura confirmada em chuva intensa

- **Ação:** auditoria de 2022-04-01, incluindo o principal núcleo de chuva
  forte entre 00:45 e 02:45 UTC.
- **Evidência:** os 95 timestamps de radar disponíveis no dia tiveram cobertura
  completa em 5, 15 e 30 minutos (95/95 em cada janela), sem violações de
  causalidade e sem lacunas. A idade da fonte mais recente foi 0 s em todos os
  casos, pois o término dos arquivos LCFA coincide com os timestamps de radar.
- **Artefato:**
  `outputs/analysis/glm/p1_coverage_event_2022-04-01/{summary.json,coverage.csv}`
  na workstation02.
- **Decisão:** a disponibilidade e a convenção temporal do GLM não bloqueiam
  P1. Avançar para um piloto que transforme flashes em atributos locais de
  contagem, energia e recência nas janelas de 5, 15 e 30 minutos.
- **Próximo passo:** implementar o extrator causal para o núcleo inicial
  00:00--03:00 UTC do evento, antes de expandir a coleta a todos os anos.

### 2026-12-20 --- P1 / GLM --- piloto de flashes em evento intenso

- **Ação:** extração causal para 00:00--03:00 UTC de 2022-04-01, em raio local
  de 20 km de cada estação. O piloto produziu, para 12 timestamps e 33
  estações, contagem de flashes, contagem de boa qualidade, energia e recência
  nas janelas históricas de 5, 15 e 30 minutos.
- **Proveniência:** 396 linhas, todos os alvos observados disponíveis e 630
  arquivos LCFA únicos. Os arquivos foram baixados temporariamente e o
  manifesto de cada fonte foi preservado.
- **Evidência diagnóstica:** a contagem local em 5 minutos teve correlação de
  Spearman 0,580 com a precipitação observada no intervalo futuro de 15 min;
  em 15 min, a correlação foi 0,562. Casos de chuva forte
  ($\geq 6{,}25$ mm/15 min) tiveram média de 18,84 flashes locais em 15 min,
  contra 7,84 nos demais casos; para extremos, a média foi 21,22.
- **Artefatos:**
  `outputs/analysis/glm/p1_flash_pilot_2022-04-01_0000-0300/` na
  workstation02, produzido por `nowcasting-build-glm-flash-pilot`.
- **Interpretação:** há sinal compatível com a hipótese de convecção, mas a
  seleção de um evento intenso, a dependência espaço-temporal entre linhas e a
  ausência de comparação com B2b/B2c impedem qualquer alegação de habilidade
  preditiva adicional.
- **Decisão:** avançar para pilotos contrastivos, com eventos úmidos e
  controles menos convectivos pareados por calendário/hora. Só após confirmar
  sinal complementar ao erro de B2b/B2c será justificada a geração histórica
  em escala anual ou o treinamento de um corretor.

### 2026-12-20 --- P1 / GLM --- controle seco espacialmente pareado

- **Ação:** extração com o mesmo contrato para 2022-04-08, 00:00--03:00 UTC:
  mesma sexta-feira, mês e horário do evento úmido. O período tinha 429 linhas
  (13 timestamps e 33 estações), máximo de 1,0 mm/15 min e nenhuma observação
  moderada ou forte.
- **Cobertura:** a auditoria independente teve 95/95 timestamps completos em
  cada janela de 5, 15 e 30 minutos, sem lacunas ou violação causal. O piloto
  usou 630 arquivos LCFA únicos.
- **Evidência diagnóstica:** cada janela de 30 min continha 21.383--26.456
  flashes no arquivo GLM completo, mas nenhum ficou a até 20 km de qualquer
  estação; todos os atributos locais de 5/15/30 min foram zero. No evento
  úmido, por contraste, 82,3\% das linhas tinham ao menos um flash local em
  15 min e 53,8\% tinham mais de cinco.
- **Interpretação:** a fonte GLM contém forte atividade elétrica remota mesmo
  em um controle seco para o Rio de Janeiro. Portanto, a agregação local não é
  um detalhe de implementação: ela é essencial para evitar que relâmpagos fora
  da área-alvo virem falsos preditores de chuva local.
- **Decisão arquitetural:** não expandir o downloader sequencial deste
  repositório para escala anual. O piloto local cumpriu a função de validar o
  contrato científico; a aquisição concorrente, cache e leitura genérica de
  LCFA devem migrar para o AtmoSeer. Este repositório reterá apenas seleção
  causal relativa ao radar, agregação local e avaliação B2b/B2c.
- **Próximo passo:** especificar no AtmoSeer uma interface versionada de
  listagem, download concorrente e leitura de flashes com manifesto; em
  seguida, formar um conjunto diagnóstico de episódios convectivos, chuva sem
  atividade elétrica local e atividade elétrica local sem chuva forte, antes
  de testar ganho residual sobre B2c.
