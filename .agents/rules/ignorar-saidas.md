---
trigger: always_on
description: "Bloqueia leitura acidental de arquivos pesados e saídas geradas"
---
Nunca liste, abra ou indexe arquivos dentro de `analises_resultados/`, `ensembles/`, `instance_outputs/`, `semantic_outputs/`, `pesos_salvos/` ou `notebooks/`, a menos que o usuário mencione o arquivo explicitamente com `@`.
