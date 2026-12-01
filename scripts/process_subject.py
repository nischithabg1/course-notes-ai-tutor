import argparse
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.subject_manager import SubjectManager
from scripts.extract_pdf import extract_text
from scripts.chunk_text import process_textbook
from scripts.generate_embeddings import generate_embeddings


def process_subject(subject_slug, pdf_path, replace=False):

    manager = SubjectManager()
    subject = manager.get_subject(subject_slug)

    if subject is None:
        raise ValueError(f"Subject '{subject_slug}' is not registered.")

    if subject["status"] == "ready" and not replace:
        raise ValueError(
            "This subject is already processed. Enable replace mode to "
            "overwrite its existing document data."
        )

    if subject["status"] == "processing":
        raise ValueError("This subject is already being processed.")

    pdf_path = Path(pdf_path).resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    processed_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / subject_slug
    )

    try:
        manager.update_status(subject_slug, "processing")

        if replace and processed_dir.exists():
            shutil.rmtree(processed_dir)

        print("\nSTEP 1: Extracting PDF text...")
        extract_text(subject_slug, pdf_path)
        print("PDF extraction completed.")

        print("\nSTEP 2: Creating text chunks...")
        process_textbook(subject_slug)
        print("Text chunking completed.")

        print("\nSTEP 3: Generating embeddings...")
        generate_embeddings(subject_slug)
        print("Embedding generation completed.")

        manager.update_status(subject_slug, "ready")

        print("\n" + "=" * 50)
        print(f"SUCCESS: {subject['name']} is now ready!")
        print("=" * 50)

        return True

    except Exception:
        manager.update_status(subject_slug, "pending")
        print(
            "\nProcessing failed. The subject status has been reset "
            "to pending."
        )
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Process a subject course notes/textbook PDF."
    )

    parser.add_argument(
        "--subject",
        required=True,
        help="Registered subject slug, e.g. operating_systems"
    )

    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the course notes or textbook PDF"
    )

    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing processed data if the subject is already ready"
    )

    args = parser.parse_args()

    process_subject(args.subject, args.pdf, replace=args.replace)


if __name__ == "__main__":
    main()