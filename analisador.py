from pathlib import Path

ROOT_DIR = Path(".")
OUTPUT_FILE = Path("estrutura_repo.txt")
MAX_DEPTH = 3

IGNORE_CONTENTS = {
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    ".vscode",
    "datasets",
    "pesos_salvos",
    "semantic_outputs",
    "ensembles",
    "analises_resultados",
    "pretrained_weights",
    "node_modules",
    "build",
    "target",
    "bin",
    ".gradle",
    ".mvn",
    "venv",
    ".venv",
}

def listar_estrutura(pasta: Path, linhas: list, prefixo: str = "", nivel: int = 0):
    if nivel > MAX_DEPTH:
        return
    try:
        itens = sorted(pasta.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError:
        linhas.append(f"{prefixo}└── [Sem permissão]")
        return

    for i, item in enumerate(itens):
        ultimo = (i == len(itens) - 1)
        conector = "└── " if ultimo else "├── "
        novo_prefixo = prefixo + ("    " if ultimo else "│   ")

        if item.is_dir():
            if item.name in IGNORE_CONTENTS:
                linhas.append(f"{prefixo}{conector}{item.name}/  [conteúdo omitido]")
            else:
                linhas.append(f"{prefixo}{conector}{item.name}/")
                listar_estrutura(item, linhas, novo_prefixo, nivel + 1)
        else:
            linhas.append(f"{prefixo}{conector}{item.name}")

if __name__ == "__main__":
    linhas = [f"{ROOT_DIR.resolve().name}/"]
    listar_estrutura(ROOT_DIR, linhas)
    OUTPUT_FILE.write_text("\n".join(linhas), encoding="utf-8")
    print(f"Estrutura salva em: {OUTPUT_FILE.resolve()}")