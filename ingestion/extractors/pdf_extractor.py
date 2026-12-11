import pdfplumber
import re

class PdfExtractor:

    @staticmethod
    def extract(file_path):
        content = []
        
        # Regex patterns for cleaning
        footer_patterns = [
            r"Exchange Plaza.*?Bandra\s*-\s*Kurla Complex.*?Mumbai",
            r"www\.[a-zA-Z0-9-]+\.(com|in|org|co\.in)",
            r"Page\s*\d+\s*of\s*\d+",
            r"^\s*\d+\s*$",
        ]
        
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                # Extract tables first
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        for row in table:
                            if row:
                                # Clean row and format it as structured text
                                row_text = " | ".join(str(cell).strip().replace('\n', ' ') for cell in row if cell)
                                if row_text:
                                    content.append(row_text)
                
                # Extract text
                text = page.extract_text()
                if text:
                    lines = text.split('\n')
                    cleaned_lines = []
                    for line in lines:
                        # Skip decorative lines
                        if re.match(r"^[_-]{5,}$", line.strip()):
                            continue
                            
                        # Check against footer/header patterns
                        skip = False
                        for pattern in footer_patterns:
                            if re.search(pattern, line, re.IGNORECASE):
                                skip = True
                                break
                        if not skip:
                            cleaned_lines.append(line)
                            
                    content.append("\n".join(cleaned_lines))
                    
        return "\n".join(content)
