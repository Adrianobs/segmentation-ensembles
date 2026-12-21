"""End-to-end synthetic tests for semantic and instance pipelines."""

from pathlib import Path

from pipelines_segmentacao.src.config import load_config
from pipelines_segmentacao.src.main import _create_synthetic_dataset, run_pipeline

def test_e2e_semantic_and_instance(tmp_path: Path):
    cfg = load_config("pipelines_segmentacao/config.yaml")
    cfg.base_dir = tmp_path
    cfg.dataset = "e2e_test"
    cfg.resolution = "64x64"
    _create_synthetic_dataset(cfg.dataset_dir, n_train=2, n_val=2, n_test=2, size=64)

    # Each operation must work independently from disk
    for op in ("train", "inference", "evaluate", "report"):
        run_pipeline(cfg, task="both", ops=[op], dry_run=True)

    assert (cfg.analysis_dir / "metrics_models_test.csv").exists()
    assert (cfg.analysis_dir / "metrics_instances_test.csv").exists()
    assert (cfg.analysis_dir / "report_semantic.html").exists()
    assert (cfg.analysis_dir / "report_instance.html").exists()
