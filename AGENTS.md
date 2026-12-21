# Governança e Contexto — segmentation-ensembles

## Mapa Rápido da Arquitetura
- `config.yaml`: parâmetros centralizados (treino, modelos, ensembles, feature flags).
- `schemas/`: contratos JSON (`config`, `instance_prediction`, `ensemble_result`).
- `src/config.py`, `src/main.py`: carregamento de configuração e CLI unificada.
- `src/shared/`: datasets, splits, I/O, métricas semânticas e de instância, avaliação.
- `src/semantic/`: modelos semânticos + `ensembles/` (registry + estratégias plugáveis).
- `src/instance/`: Mask R-CNN + `ensembles/` (interface base, registry, stub plugável).
- `src/reporting/`: relatórios HTML compactos.
- `specs/capacidades/`: especificações vivas por domínio.
- `changes/`: propostas ativas, `_template/` e `archive/`.
- `scripts/`: `check_architecture.py` e `verify_all.py`.
- `tests/`: `unit/`, `integration/`, `e2e/`.

## Regras de Integridade Científica
- Nunca introduzir *data leakage* entre splits de treino, validação e teste.
- Preservar integridade de splits por paciente quando aplicável.
- Validar shapes, dtypes e faixas de probabilidade (`[0, 1]`) em tensores/arrays.
- Não alterar resultados experimentais salvos nem apagar `notebooks/`.

## Regras de Leitura Econômica (OBRIGATÓRIO)
NUNCA liste, abra ou indexe:
`datasets/`, `pesos_salvos/`, `analises_resultados/`, `ensembles/`, `instance_outputs/`, `semantic_outputs/`, `notebooks/`, `.venv/`, `.git/`.

## Comandos de Validação
- Verificação completa: `python scripts/verify_all.py`
- Arquitetura: `python scripts/check_architecture.py`
- Testes unitários: `pytest tests/unit/`
- Testes de integração: `pytest tests/integration/`
- Execução local: `./run_local.ps1` ou `python src/main.py`
