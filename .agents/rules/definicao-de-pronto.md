---
trigger: always_on
description: "Critérios de pronto sincronizados com código, testes, specs e verify_all.py"
---
# Definição de Pronto

Nenhuma feature ou alteração está concluída apenas com edição em `src/`:
1. **Testes:** Crie ou atualize testes em `tests/unit/`, `tests/integration/` ou `tests/e2e/` cobrindo os cenários `WHEN/THEN`.
2. **Specs e Arquitetura:** Atualize apenas o `SPEC.md` afetado em `specs/capacidades/` (e `ARCHITECTURE.md` se fluxos ou fronteiras mudarem).
3. **Verificação:** Execute `python scripts/verify_all.py` e garanta status verde em todas as etapas.
4. **Encerramento:** Liste exatamente os arquivos de código, teste, spec e doc alterados.
