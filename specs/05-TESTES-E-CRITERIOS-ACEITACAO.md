# 05 — Suíte de Testes Automatizados (`pytest`) no Docker

## Testes Obrigatórios em `src/tests/`
1. `test_environment.py`: Valida PyTorch + CUDA, `segmentation_models_pytorch`, `timm`, `torch_uncertainty` e forward sintético de todas as combinações encoder/decoder configuradas (`validate_environment(check_models=True)`)[cite: 11].
2. `test_shared_modules.py`: Testa carregamento de splits 2/3/5 canais, extração de alvos de instâncias a partir de máscaras inteiras e consistência matemática de todas as métricas semânticas e de instância[cite: 11, 14].
3. `test_pipelines_e2e.py`: Executa fluxo sintético rápido (CPU/GPU) de treino -> checkpoint -> inferência -> avaliação CSV -> relatório HTML somente-leitura tanto para `--task semantic` quanto para `--task instance`, verificando que nenhum arquivo temporário vaza para fora dos diretórios esperados[cite: 11, 14].