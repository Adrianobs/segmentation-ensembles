from pathlib import Path
import shutil
import pandas as pd

# ============================================================
# CONFIGURAÇÕES
# ============================================================
SPLITS_BASE = Path("datasets/amelo_ameca_splits_por_mag")
OUTPUT_RECONSTRUIDO = Path("resultados/amelo-ameca-segmentado")

# Informe aqui a pasta onde estão as imagens/máscaras segmentadas
# para cada magnificação (ajuste conforme o caminho de saída do seu pipeline)
PREDICTIONS_BY_MAG = {
    "5x":  Path("semantic_outputs/amelo_ameca_5x"),
    "10x": Path("semantic_outputs/amelo_ameca_10x"),
    "20x": Path("semantic_outputs/amelo_ameca_20x"),
    "40x": Path("semantic_outputs/amelo_ameca_40x"),
}

# Extensões aceitas para as saídas segmentadas
PRED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"}

# Caso o nome da predição tenha algum sufixo (ex: "_pred" ou "_mask"),
# coloque aqui. Se for o mesmo nome da imagem original, deixe vazio "".
PRED_SUFFIX = ""

# Se quiser salvar uma cópia do manifesto consolidado dentro da pasta final
SAVE_CONSOLIDATED_MANIFEST = True

# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================
def indexar_predicoes(pred_root: Path):
    """
    Cria um índice {stem: Path} procurando recursivamente dentro de pred_root.
    Funciona tanto se os arquivos estiverem separados em train/val/test
    quanto se estiverem todos em uma única pasta.
    """
    indice = {}
    if not pred_root.exists():
        print(f"[ERRO] Pasta de predições não encontrada: {pred_root}")
        return indice

    for p in pred_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in PRED_EXTS:
            stem = p.stem
            if PRED_SUFFIX and stem.endswith(PRED_SUFFIX):
                stem = stem[: -len(PRED_SUFFIX)]
            indice[stem] = p
    return indice

# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================
def reconstruir_estrutura_original():
    OUTPUT_RECONSTRUIDO.mkdir(parents=True, exist_ok=True)
    all_rows = []
    total_copiados = 0
    total_faltantes = 0

    for mag, pred_root in PREDICTIONS_BY_MAG.items():
        manifest_path = SPLITS_BASE / f"amelo_ameca_{mag}" / "manifest_reconstrucao.csv"
        if not manifest_path.exists():
            print(f"[ERRO] Manifesto não encontrado para {mag}: {manifest_path}")
            continue

        df_manifest = pd.read_csv(manifest_path)
        indice_preds = indexar_predicoes(pred_root)

        print(f"\n[{mag}] Encontradas {len(indice_preds)} predições em {pred_root}")

        copiados_mag = 0
        faltantes_mag = 0

        for _, row in df_manifest.iterrows():
            stem = str(row["stem"])
            cls_name = str(row["class_name"])
            case_name = str(row["case_name"])
            split_name = str(row["split"])

            pred_path = indice_preds.get(stem)
            if pred_path is None:
                print(f"[AVISO] Predição não encontrada para [{mag} | {split_name}] {row['filename']}")
                faltantes_mag += 1
                total_faltantes += 1
                continue

            # Estrutura final: OUTPUT_RECONSTRUIDO / class_name / case_name / mag / arquivo
            dst_dir = OUTPUT_RECONSTRUIDO / cls_name / case_name / mag
            dst_dir.mkdir(parents=True, exist_ok=True)

            # Mantém a extensão real do arquivo predito (ex: .png ou .npy)
            dst_path = dst_dir / f"{stem}{pred_path.suffix}"
            shutil.copy2(pred_path, dst_path)

            all_rows.append({
                "filename": dst_path.name,
                "class_name": cls_name,
                "case_name": case_name,
                "magnification": mag,
                "split_origem": split_name,
                "pred_origem": str(pred_path),
                "destino_final": str(dst_path),
            })
            copiados_mag += 1
            total_copiados += 1

        print(f"[{mag}] Reestruturados: {copiados_mag} | Faltantes: {faltantes_mag}")

    if SAVE_CONSOLIDATED_MANIFEST and all_rows:
        df_final = pd.DataFrame(all_rows)
        out_csv = OUTPUT_RECONSTRUIDO / "manifest_segmentado_consolidado.csv"
        df_final.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"\nManifesto consolidado salvo em: {out_csv}")

    print(f"\n=== RESUMO FINAL ===")
    print(f"Total reestruturado: {total_copiados}")
    print(f"Total faltante:      {total_faltantes}")
    print(f"Pasta de saída:      {OUTPUT_RECONSTRUIDO}")

if __name__ == "__main__":
    reconstruir_estrutura_original()