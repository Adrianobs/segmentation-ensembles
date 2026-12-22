from pathlib import Path
import shutil
import yaml
import pandas as pd

# ============================================================
# CONFIGURAÇÕES
# ============================================================
DATASET_ROOT = Path("datasets/amelo-ameca-dataset")
YAML_PATH = DATASET_ROOT / "amelo_ameca_split.yml"
OUTPUT_BASE = Path("datasets/amelo_ameca_splits_por_mag")

MAGNIFICATIONS = ["5x", "10x", "20x", "40x"]
CLASSES = ["ameca", "amelo"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# True: copia os arquivos (mais seguro)
# False: move os arquivos
COPY_FILES = True

# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================
def separar_splits_por_magnificacao():
    with open(YAML_PATH, "r", encoding="utf-8") as f:
        split_cfg = yaml.safe_load(f)

    split_map = {}
    for split_name, key in [
        ("train", "train_cases"),
        ("val", "val_cases"),
        ("test", "test_cases"),
    ]:
        for case_name in split_cfg.get(key, []):
            split_map[case_name.strip()] = split_name

    print(f"Total de casos mapeados no YAML: {len(split_map)}")

    for mag in MAGNIFICATIONS:
        out_mag_dir = OUTPUT_BASE / f"amelo_ameca_{mag}"
        manifest_rows = []
        missing_masks = 0
        copied_count = 0

        for split_name in ["train", "val", "test"]:
            (out_mag_dir / split_name / "imgs").mkdir(parents=True, exist_ok=True)
            (out_mag_dir / split_name / "masks").mkdir(parents=True, exist_ok=True)

        for cls_name in CLASSES:
            orig_cls_dir = DATASET_ROOT / "original" / cls_name
            mask_cls_dir = DATASET_ROOT / "masks" / cls_name

            if not orig_cls_dir.exists():
                print(f"[AVISO] Pasta não encontrada: {orig_cls_dir}")
                continue

            for case_dir in sorted(orig_cls_dir.iterdir()):
                if not case_dir.is_dir():
                    continue

                case_name = case_dir.name
                split_name = split_map.get(case_name.strip())

                if split_name is None:
                    print(f"[AVISO] Caso '{case_name}' não encontrado no YAML. Pulando.")
                    continue

                mag_img_dir = case_dir / mag
                mag_mask_dir = mask_cls_dir / case_name / mag

                if not mag_img_dir.exists():
                    print(f"[AVISO] Magnificação não encontrada: {mag_img_dir}")
                    continue

                for img_path in sorted(mag_img_dir.iterdir()):
                    if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                        continue

                    mask_path = mag_mask_dir / img_path.name
                    if not mask_path.exists():
                        # Fallback caso a máscara tenha extensão diferente
                        candidates = list(mag_mask_dir.glob(f"{img_path.stem}.*")) if mag_mask_dir.exists() else []
                        mask_path = candidates[0] if candidates else None

                    if mask_path is None or not mask_path.exists():
                        print(f"[ERRO] Máscara ausente para: {img_path}")
                        missing_masks += 1
                        continue

                    dst_img = out_mag_dir / split_name / "imgs" / img_path.name
                    dst_mask = out_mag_dir / split_name / "masks" / mask_path.name

                    if COPY_FILES:
                        shutil.copy2(img_path, dst_img)
                        shutil.copy2(mask_path, dst_mask)
                    else:
                        shutil.move(str(img_path), str(dst_img))
                        shutil.move(str(mask_path), str(dst_mask))

                    manifest_rows.append({
                        "filename": img_path.name,
                        "stem": img_path.stem,
                        "split": split_name,
                        "class_name": cls_name,
                        "case_name": case_name,
                        "magnification": mag,
                        "original_rel_path": str(Path(cls_name) / case_name / mag / img_path.name),
                        "split_img_path": str(dst_img),
                        "split_mask_path": str(dst_mask),
                    })
                    copied_count += 1

        df_manifest = pd.DataFrame(manifest_rows)
        manifest_path = out_mag_dir / "manifest_reconstrucao.csv"
        df_manifest.to_csv(manifest_path, index=False, encoding="utf-8")

        print(f"\n[{mag}] Concluído: {copied_count} pares copiados | Máscaras ausentes: {missing_masks}")
        print(f"       Manifesto salvo em: {manifest_path}")
        if not df_manifest.empty:
            print(df_manifest["split"].value_counts().to_dict())

if __name__ == "__main__":
    separar_splits_por_magnificacao()