import json
import logging
import urllib.request

from app.config.ldap_config import settings
from app.services.interfaces.email_service import EmailService

logger = logging.getLogger(__name__)


class SplitterEmailService(EmailService):
    """
    Splitter API implementation of EmailService for production environments.
    """

    def _send_via_splitter(self, to_email: str, subject: str, body: str):
        import requests
        # Build form fields exactly matching the working organization production code (multipart/form-data)
        form_fields = {
            "from": (None, settings.SPLITTER_EMAIL_FROM),
            "to": (None, to_email),
            "subject": (None, subject),
            "html": (None, body),
            "appName": (None, settings.SPLITTER_APP_NAME),
        }
        url = settings.SPLITTER_URL or settings.SPLITTER_BASE_URL
        header_name = settings.SPLITTER_HEADER_NAME or "X-API-Key"
        header_value = settings.SPLITTER_HEADER_VALUE or settings.SPLITTER_API_KEY
        headers = {
            header_name: header_value
        }
        try:
            logger.info("SplitterEmailService: Sending request (multipart/form-data) to %s", url)
            logger.info("SplitterEmailService: Headers: %s=%s", header_name, header_value[:10] + "..." if header_value else "None")
            logger.info("SplitterEmailService: Payload from=%s to=%s subject=%s appName=%s",
                        settings.SPLITTER_EMAIL_FROM, to_email, subject, settings.SPLITTER_APP_NAME)
            # verify=False is equivalent to ssl._create_unverified_context()
            resp = requests.post(
                url,
                files=form_fields,
                headers=headers,
                timeout=10,
                verify=False
            )
            logger.info("SplitterEmailService: Splitter API response status %s: %s", resp.status_code, resp.text[:300])
            if resp.status_code != 200:
                raise Exception(f"Splitter returned HTTP {resp.status_code}")
        except Exception as e:
            logger.error("SplitterEmailService: Failed to send email to %s via Splitter API: %s", to_email, str(e))
            raise Exception(f"Failed to send email via Splitter API: {e}")



    def send_login_otp(self, email: str, otp: str):
        subject = "Enforcement Service - Login OTP"
        body = f"Your OTP code is: {otp}. It will expire in {settings.OTP_EXPIRATION_MINUTES} minutes."
        self._send_via_splitter(email, subject, body)

    def send_forgot_password_otp(self, email: str, otp: str):
        subject = "Enforcement Service - Forgot Password OTP"
        body = f"Your Forgot Password OTP code is: {otp}. It will expire in {settings.OTP_EXPIRATION_MINUTES} minutes."
        self._send_via_splitter(email, subject, body)

