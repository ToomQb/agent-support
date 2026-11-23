"""Modèle d'embedding : le MiniLM ONNX par défaut de ChromaDB, stocké dans le projet.

Par défaut, ChromaDB télécharge le modèle (archive de 83 Mo, vérifiée par SHA-256)
dans ~/.cache/chroma, hors du projet. On le redirige vers un dossier choisi
(data/models/ dans les scripts). Rien n'est téléchargé à la création de l'objet :
seulement au premier calcul d'embedding.

Caractéristiques à connaître : all-MiniLM-L6-v2, 384 dimensions, vecteurs normalisés,
entraîné sur de l'anglais, textes tronqués à 256 tokens (~1000 caractères).
"""

from __future__ import annotations

from pathlib import Path

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


class ProjectMiniLM(ONNXMiniLM_L6_V2):
    def __init__(self, models_dir: Path) -> None:
        super().__init__()
        # attribut d'instance : la classe parente l'utilise pour télécharger et charger
        self.DOWNLOAD_PATH = Path(models_dir) / self.MODEL_NAME

    def is_downloaded(self) -> bool:
        return (self.DOWNLOAD_PATH / self.EXTRACTED_FOLDER_NAME / "model.onnx").exists()
