---
description: "Fluxo completo para implementar uma nova feature atualizando código, testes, docs e specs"
---
Implemente a funcionalidade solicitada pelo usuário seguindo estritamente estas quatro etapas em ordem:

1. **Mapeamento:** Leia apenas o mapa relevante em @docs/arquitetura-python.md ou @docs/arquitetura-qupath.md e os arquivos-alvo mencionados com `@`.
2. **Implementação:** Escreva o código da feature e os testes unitários correspondentes.
3. **Sincronização Documental:** Atualize o arquivo em `docs/` e o arquivo correspondente em `specs/` caso haja mudança de fluxo, contrato, CLI ou configuração.
4. **Auditoria:** Acione o subagente @auditor para validar o `git diff` antes de encerrar.

