import zipfile
from pathlib import Path


class ZipExtractor:

    @staticmethod
    def extract(zip_file_path):
        extracted_files = []
        zip_path = Path(zip_file_path)
        extract_folder = zip_path.parent / zip_path.stem
        extract_folder.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
            zip_ref.extractall(extract_folder)

        for file in extract_folder.rglob("*"):
            if not file.is_file():
                continue
            if file.suffix.lower() == ".zip":
                extracted_files.extend(ZipExtractor.extract(str(file)))
            else:
                extracted_files.append(str(file))

        return extracted_files
