# Proposal: 001-reestruturacao-base

## Objetivo
Reestruturar o repositório (`segmentation-ensembles`) para suportar de forma modular e extensível a evolução de ensembles semânticos para ensembles de instâncias, com governança enxuta para agentes de IA e economia máxima de tokens.

## Escopo
- Governança `.agents/` (`planejador`, `implementador`, `auditor`), `AGENTS.md`, `.aiignore`, `.geminiignore`.
- Specs vivas em `specs/capacidades/` e fluxo `changes/`.
- Contratos JSON em `schemas/`.
- Registries leves para `src/semantic/ensembles/` e `src/instance/ensembles/`.
- Testes organizados em `tests/{unit,integration,e2e}/` e scripts `scripts/check_architecture.py` e `scripts/verify_all.py`.
- Documentação enxuta em `docs/ARCHITECTURE.md`.

## Fora do Escopo
- Implementação de algoritmos complexos de ensemble de instâncias (ex.: WBF/Soft-NMS).
- Alteração de resultados experimentais salvos ou notebooks.
