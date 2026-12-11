from bs4 import BeautifulSoup


class HtmlExtractor:

    @staticmethod
    def extract(file_path):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            soup = BeautifulSoup(file.read(), "lxml")
        return soup.get_text(separator="\n", strip=True)
