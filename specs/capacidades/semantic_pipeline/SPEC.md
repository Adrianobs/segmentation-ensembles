# Capacidade: `semantic_pipeline`

## Escopo
- `src/semantic/models.py`: modelos semânticos (SMP + Foundation Models).
- `src/semantic/pipeline.py`: treino, inferência e avaliação semântica.
- `src/semantic/ensembles/`: `registry.py`, `core.py` (`uniform`, `adaptive_image`, `adaptive_region`, `adaptive_pixel`, `compute_uncertainty_maps`) e `__init__.py` (reexportação).

## Regras
- Entrada de fusão: `probs_stack` com shape `(E, H, W)` em `[0, 1]`.
- `src/semantic/` não pode importar `src/instance/`.

## Cenários
- **WHEN** `fuse_probabilities` recebe `probs_stack` de shape `(E, H, W)` com valores em `[0, 1]` **THEN** retorna mapa fusionado `(H, W)` em `[0, 1]`.
- **WHEN** uma estratégia registrada (ex.: `uniform`) é selecionada **THEN** o `registry.py` resolve a função sem modificar `core.py`.
- **WHEN** um módulo em `src/semantic/` importa `src/instance/` (absoluto ou relativo) **THEN** `scripts/check_architecture.py` falha.
- **WHEN** `infer_semantic_model` ou `run_ensembles` executam com `inference_splits` **THEN** cada split é salvo em seu próprio subdiretório (`.../<split>/probs` e `.../<split>/masks`) em modo `model.eval()`/`torch.no_grad()` sem sobrescrita.
- **WHEN** `run_contribution` é chamado com `split != "test"` **THEN** lança `ValueError`.
