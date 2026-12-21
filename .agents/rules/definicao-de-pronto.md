---
trigger: always_on
description: "Exige atualização sincronizada de código, testes, docs e specs ao criar ou alterar funcionalidades"
---
# Definição de Pronto para Novas Features e Alterações

Nenhuma tarefa de criação ou alteração de funcionalidade está concluída apenas com a edição do código-fonte. Ao finalizar qualquer mudança estrutural ou nova feature, execute obrigatoriamente estas verificações:

1. **Testes:** Atualize ou crie testes unitários correspondentes em `pipelines_segmentacao/src/tests/` ou `qupath_plugin_instance/src/test/`.
2. **Mapas Rápidos:** Se a alteração mudar fluxos de dados, parâmetros de `config.yaml`, contrato de `model-config.json` ou responsabilidades de classes, atualize @docs/arquitetura-python.md ou @docs/arquitetura-qupath.md mantendo o limite de 80 linhas.
3. **Especificações:** Atualize apenas o arquivo específico dentro de `pipelines_segmentacao/specs/` ou `qupath_plugin_instance/specs/` que documenta o módulo alterado, registrando a nova regra ou comportamento.
4. **Revisão:** Liste no encerramento da resposta exatamente quais arquivos de código, teste, doc e spec foram atualizados.

