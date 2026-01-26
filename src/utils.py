# src/utils.py
from pathlib import Path

def get_asset_path(*parts: str) -> str:
    """
    Mengembalikan path absolut ke file di folder assets/ relatif terhadap root proyek.
    Contoh: get_asset_path("images", "train_batch0.jpg")
    """
    root = Path(__file__).parent.parent 
    return str(root / "assets" / Path(*parts))