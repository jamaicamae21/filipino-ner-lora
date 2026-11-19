"""Filesystem locations shared by training and standalone scripts."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CRF_RESULTS_DIR = ROOT / "results" / "crf"
ARCHIVED_CRF_RESULTS_DIR = ROOT / "results" / "crf_only"


def crf_plot_input_dir(*filenames: str) -> Path:
    """Find one complete CRF input set for a visualization."""
    missing_by_dir = {}
    for directory in (CRF_RESULTS_DIR, ARCHIVED_CRF_RESULTS_DIR):
        missing = [name for name in filenames if not (directory / name).is_file()]
        if not missing:
            print(f"Reading CRF artifacts from {directory}")
            return directory
        missing_by_dir[directory] = ", ".join(missing)

    details = "\n".join(
        f"  {directory}: missing {missing}"
        for directory, missing in missing_by_dir.items()
    )
    raise FileNotFoundError(f"No complete CRF input set found.\n{details}")
