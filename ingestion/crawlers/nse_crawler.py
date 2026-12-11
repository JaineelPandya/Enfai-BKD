import requests

from config.nse_departments import NSE_DEPARTMENTS
from utils.logger import get_logger

logger = get_logger(__name__)


class NSECrawler:

    BASE_URL = "https://www.nseindia.com/api/circulars"

    def __init__(self):
        self.session = requests.Session()
        self.headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        self.session.get("https://www.nseindia.com", headers=self.headers, timeout=30)

    def get_department_circulars(self, department, from_date, to_date):
        url = f"{self.BASE_URL}?fromDate={from_date}&toDate={to_date}&dept={department}"
        response = self.session.get(url, headers=self.headers, timeout=60)
        response.raise_for_status()
        return response.json()["data"]

    def get_all_circulars(self, from_date, to_date):
        all_circulars = []

        for dept in NSE_DEPARTMENTS:
            logger.info(f"Fetching {dept}")
            try:
                records = self.get_department_circulars(dept, from_date, to_date)
                all_circulars.extend(records)
                logger.info(f"{dept} -> {len(records)}")
            except Exception as ex:
                logger.error(f"{dept} failed : {ex}")

        return all_circulars
