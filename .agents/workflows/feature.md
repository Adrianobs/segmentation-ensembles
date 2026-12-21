---
description: "Fluxo SDD para implementar uma nova feature em segmentation-ensembles"
---
Siga estas 4 etapas em ordem:

1. **Planejamento (`agents/planejador.yaml`):** Leia `ARCHITECTURE.md`, o `SPEC.md` do domínio em `specs/capacidades/` e os `schemas/` relevantes; crie `changes/NNN-nome/{proposal,design,tasks}.md`.
2. **Implementação (`agents/implementador.yaml`):** Implemente apenas os arquivos listados em `design.md` (preferindo plugins em `registry.py`) e os testes em `tests/` cobrindo os cenários `WHEN/THEN`.
3. **Verificação e Specs:** Atualize o `SPEC.md` afetado se o contrato mudar e execute `python scripts/verify_all.py`.
4. **Auditoria (`agents/auditor.yaml`):** Valide o `git diff`, conformidade com `schemas/` e ausência de *data leakage* antes de mover `changes/NNN-nome/` para `changes/archive/`.
