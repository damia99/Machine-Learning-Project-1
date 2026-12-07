
from pathlib import Path
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


# Local dataset path
DATASET_PATH = Path(__file__).resolve().parent / "lingspam_public"

VERSIONS = ["bare", "stop", "lemm", "lemm_stop"]


# Load, parse and tokenize emails
def load_corpus(dataset_path=DATASET_PATH):

    documents = []

    for version in VERSIONS:

        folder = dataset_path / version

        if not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")

        for fold in range(1, 11):

            fold_path = folder / f"part{fold}"

            if not fold_path.is_dir():
                raise FileNotFoundError(
                    f"Missing fold: {fold_path}"
                )

            for file in sorted(fold_path.glob("*.txt")):

                text = file.read_text(encoding="latin-1")

                subject = ""
                body_lines = []

                for line in text.splitlines():

                    if line.lower().startswith("subject:"):
                        subject += " " + line.split(":", 1)[1]

                    else:
                        body_lines.append(line)

                body = "\n".join(body_lines)

                subject_tokens = re.findall(
                    r"\S+", subject.lower()
                )

                body_tokens = re.findall(
                    r"\S+", body.lower()
                )

                tokens = subject_tokens + body_tokens

                label = (
                    "Spam"
                    if file.name.startswith("spmsg")
                    else "Ham"
                )

                documents.append({
                    "version": version,
                    "fold": fold,
                    "filename": file.name,
                    "label": label,
                    "subject_tokens": subject_tokens,
                    "body_tokens": body_tokens,
                    "tokens": tokens
                })

    return documents


# Build term-frequency matrices
def build_matrices(documents):

    matrices = {}
    vectorizers = {}

    for version in VERSIONS:

        records = [
            d for d in documents
            if d["version"] == version
        ]

        vectorizer = CountVectorizer(
            analyzer=lambda tokens: tokens
        )

        X = vectorizer.fit_transform(
            [d["tokens"] for d in records]
        )

        matrices[version] = X
        vectorizers[version] = vectorizer

    return matrices, vectorizers


# Retrieve matrix, labels and fold numbers
def get_version_data(documents, matrices, version):

    records = [
        d for d in documents
        if d["version"] == version
    ]

    X = matrices[version]

    y = np.array([
        d["label"] for d in records
    ])

    folds = np.array([
        d["fold"] for d in records
    ])

    return X, y, folds


# Test preprocessing implementation
if __name__ == "__main__":

    print("Loading Ling-Spam corpus...")

    documents = load_corpus()

    print("\nTotal email records:", len(documents))

    print("\nBuilding term-frequency matrices...")

    matrices, vectorizers = build_matrices(documents)

    for version in VERSIONS:

        X, y, folds = get_version_data(
            documents, matrices, version
        )

        print(f"\n--- {version.upper()} ---")
        print("Number of emails:", X.shape[0])
        print("Number of unique tokens:", X.shape[1])
        print("Matrix shape:", X.shape)
        print("Spam:", np.sum(y == "Spam"))
        print("Ham:", np.sum(y == "Ham"))
        print("Number of folds:", len(np.unique(folds)))

    print("\nPreprocessing completed successfully!")
