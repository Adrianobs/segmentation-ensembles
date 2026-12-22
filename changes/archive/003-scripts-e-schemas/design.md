# Design: 003-scripts-e-schemas

## Arquivos a Criar / Alterar
- `schemas/config.schema.json` (criar ou restaurar do Git)
- `schemas/instance_prediction.schema.json` (criar ou restaurar do Git)
- `schemas/ensemble_result.schema.json` (criar ou restaurar do Git)
- `scripts/check_architecture.py` (criar ou restaurar do Git)
- `scripts/verify_all.py` (criar ou restaurar do Git)

Nenhum arquivo em `src/`, `tests/` ou `config.yaml` será alterado nesta etapa de planejamento; na implementação também não são esperadas alterações em `src/`, `tests/` ou `config.yaml`, salvo se `verify_all.py` revelar alguma inconsistência pré-existente a ser reportada.

## Etapa 0: Verificação do Histórico Git
Antes de recriar qualquer arquivo, o executor deve executar:
- `git status`
- `git log -n 5 --stat`

Se `schemas/` ou `scripts/` existirem no histórico recente, restaurá-los e apenas alinhar ao estado atual do repositório; caso contrário, criá-los do zero conforme as especificações abaixo.

## Contratos e Schemas

### 1. `schemas/config.schema.json`
JSON Schema (Draft 2020-12 ou Draft 7, compatível com `jsonschema`) validando a estrutura de `config.yaml`:
- Campos de topo: `seed` (integer), `dataset` (string), `resolution` (string), `ops` (array de strings), `paths` (object com `datasets_root`, `weights_root`, `semantic_outputs_root`, `instance_outputs_root`, `ensembles_root`, `analysis_root`), `training` (object), `semantic` (object), `ensembles` (object), `instance` (object).
- Bloco `instance`:
  - `epochs`, `batch_size`, `lr`, `score_threshold` (number em `[0, 1]`), `num_classes` (integer >= 1), `backbones` (array de strings).
  - Bloco `instance.ensembles`:
    - `iou_threshold` (number em `[0, 1]`)
    - `matching_algorithm` (`"greedy"` ou `"hungarian"`)
    - `min_votes` (integer >= 1)
    - `boundary_width` (integer >= 1)
    - `reweight_alpha` (number)
    - `score_threshold` (number em `[0, 1]`)
    - `methods` (object mapeando nome da estratégia para objeto com `enabled` boolean obrigatório e parâmetros opcionais como `boundary_width`, `score_threshold`, `reweight_alpha`).

### 2. `schemas/instance_prediction.schema.json`
Alinhado ao dataclass `InstancePrediction` em `src/instance/ensembles/base.py`:
- `required`: `["image_id", "model_id", "boxes", "labels", "scores", "masks", "metadata"]`
- `properties`:
  - `image_id`: `string`
  - `model_id`: `string`
  - `boxes`: `array` de arrays de 4 números (`[x1, y1, x2, y2]`)
  - `labels`: `array` de `integer`
  - `scores`: `array` de `number` com `minimum: 0.0` e `maximum: 1.0`
  - `masks`: `array` (aceitando matrizes numéricas 2D/referências serializáveis conforme representação adotada)
  - `metadata`: `object`

### 3. `schemas/ensemble_result.schema.json`
Contrato genérico para resultados agregados de ensemble (semântico ou de instância):
- `required`: `["method", "metrics"]`
- `properties`:
  - `method`: `string`
  - `task`: `string` (enum opcional: `["semantic", "instance"]`)
  - `dataset`: `string`
  - `split`: `string` (ex.: `"val"`, `"test"`)
  - `models`: `array` de `string`
  - `metrics`: `object` (chaves string com valores numéricos)
  - `metadata`: `object`

## Scripts de Verificação

### 4. `scripts/check_architecture.py`
Valida invariantes estruturais e fronteiras de importação usando `pathlib` e `ast`:
1. Existência dos 3 arquivos em `schemas/`: `config.schema.json`, `instance_prediction.schema.json`, `ensemble_result.schema.json`.
2. Ausência do diretório `src/tests/`.
3. Diretório `specs/` contendo apenas o subdiretório `capacidades/` (sem arquivos ou pastas soltas fora do padrão).
4. Análise AST de todos os `.py` em `src/` bloqueando imports absolutos **e relativos** indevidos entre `semantic`, `instance` e `shared`:
   - `src/semantic/` não pode importar `src.instance` / `instance` (nem via import relativo cruzando fronteira).
   - `src/instance/` não pode importar `src.semantic` / `semantic` (nem via import relativo cruzando fronteira).
   - `src/shared/` não pode importar `src.semantic`, `semantic`, `src.instance` ou `instance` (nem via import relativo cruzando fronteira).
5. Sai com código `0` se todas as checagens passarem; imprime cada violação encontrada e sai com código `1` caso contrário.

### 5. `scripts/verify_all.py`
Orquestra a validação completa do repositório em sequência, parando ou acumulando falhas e saindo com código diferente de `0` se qualquer etapa falhar:
1. Executa `python scripts/check_architecture.py`.
2. Valida sintaxe JSON de todos os arquivos em `schemas/*.schema.json`.
3. Carrega `config.yaml` (via `yaml.safe_load`) e valida conformidade contra `schemas/config.schema.json` usando `jsonschema`.
4. Executa `pytest -q tests/unit`, `pytest -q tests/integration` e `pytest -q tests/e2e` (via `sys.executable -m pytest`).

## Riscos e Integridade Científica
- Nenhum risco de *data leakage* ou quebra de split por paciente: schemas e scripts atuam apenas sobre contratos de configuração, estrutura de pacotes e execução de testes.
- A validação de `scores` em `[0, 1]` reforça a integridade numérica das predições de instância.
- Compatibilidade retroativa: os schemas devem aceitar chaves adicionais (`additionalProperties: true`) em blocos sujeitos a evolução (como `metadata` e `methods.<nome>`) onde apropriado, evitando quebrar experimentos existentes.
