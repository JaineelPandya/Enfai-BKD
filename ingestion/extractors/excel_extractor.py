import pandas as pd
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


class ExcelExtractor:

    @staticmethod
    def extract(file_path):
        content = []
        extension = Path(file_path).suffix.lower()
        
        try:
            # For .xls files, explicitly use xlrd engine (requires xlrd<2.0)
            # For .xlsx files, use openpyxl engine (more reliable)
            if extension == ".xls":
                sheets = pd.read_excel(file_path, sheet_name=None, engine="xlrd")
            else:
                sheets = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
        except ImportError as e:
            logger.error(f"Missing dependency for Excel file: {e}")
            if "xlrd" in str(e):
                logger.error(
                    "Install xlrd < 2.0 for .xls support: pip install 'xlrd<2.0.0'"
                )
            elif "openpyxl" in str(e):
                logger.error(
                    "Install openpyxl for .xlsx support: pip install openpyxl"
                )
            raise
        except Exception as e:
            logger.error(f"Error reading Excel file {file_path}: {e}")
            raise
        
        for sheet_name, df in sheets.items():
            content.append(f"Sheet : {sheet_name}")
            content.append(df.to_string(index=False))
        return "\n".join(content)
