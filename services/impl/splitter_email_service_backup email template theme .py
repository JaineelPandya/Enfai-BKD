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
        username = email.split("@")[0] if "@" in email else email
        subject = "Enforcement AI : Login OTP"
        body = (
            f"<!DOCTYPE html>\n"
            f"<html>\n"
            f"<head>\n"
            f"    <meta charset=\"utf-8\">\n"
            f"    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            f"    <title>Email Authentication OTP</title>\n"
            f"</head>\n"
            f"<body style=\"margin: 0; padding: 0; background-color: #f7fafc; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;\">\n"
            f"    <table role=\"presentation\" cellpadding=\"0\" cellspacing=\"0\" width=\"100%\" style=\"background-color: #f7fafc; padding: 40px 0;\">\n"
            f"        <tr>\n"
            f"            <td align=\"center\">\n"
            f"                <table role=\"presentation\" cellpadding=\"0\" cellspacing=\"0\" width=\"600\" style=\"background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); border-collapse: separate; overflow: hidden;\">\n"
            f"                    <tr>\n"
            f"                        <td style=\"background-color: #5b0bb6cc; padding: 24px; text-align: center;\">\n"
            f"                            <h1 style=\"margin: 0; color: #ffffff; font-size: 22px; font-weight: 600; letter-spacing: 0.5px;\">Enforcement AI</h1>\n"
            f"                        </td>\n"
            f"                    </tr>\n"
            f"                    <tr>\n"
            f"                        <td style=\"padding: 40px 32px; color: #2d3748;\">\n"
            f"                            <p style=\"margin-top: 0; margin-bottom: 24px; font-size: 16px; line-height: 1.6; color: #1a202c; font-weight: 500;\">Dear {username},</p>\n"
            f"                            <p style=\"margin-bottom: 24px; font-size: 15px; line-height: 1.6; color: #4a5568;\">Kindly note your One-Time Password (OTP) for email authentication. Please use this code to complete your login verification:</p>\n"
            f"                            <div style=\"background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 20px; text-align: center; margin: 30px 0;\">\n"
            f"                                <div style=\"font-family: 'Courier New', Courier, monospace; font-size: 32px; font-weight: 700; color: #1a365d; letter-spacing: 4px;\">{otp}</div>\n"
            f"                                <div style=\"margin-top: 8px; font-size: 12px; color: #718096;\">Code is valid for the next {settings.OTP_EXPIRATION_MINUTES} minutes</div>\n"
            f"                            </div>\n"
            f"                            <p style=\"font-size: 13px; line-height: 1.5; color: #c53030; background-color: #fff5f5; border-left: 4px solid #f56565; padding: 12px 16px; margin: 24px 0; border-radius: 0 4px 4px 0;\">\n"
            f"                                <strong>Important Security Note:</strong> OTPs are secret and confidential. Do not disclose this code to anyone, including SURV Portal administrators.\n"
            f"                            </p>\n"
            f"                            <p style=\"margin-bottom: 0; font-size: 15px; line-height: 1.6; color: #4a5568;\">\n"
            f"                                Best regards,<br>\n"
            f"                                <span style=\"font-weight: 600; color: #1a365d;\">Enforcement AI Team</span>\n"
            f"                            </p>\n"
            f"                        </td>\n"
            f"                    </tr>\n"
            f"                    <tr>\n"
            f"                        <td style=\"background-color: #edf2f7; padding: 20px 32px; text-align: center; border-top: 1px solid #e2e8f0;\">\n"
            f"                            <p style=\"margin: 0; font-size: 11px; color: #718096; line-height: 1.4;\">*** This is an auto-generated email. Please do not reply to this message. ***</p>\n"
            f"                        </td>\n"
            f"                    </tr>\n"
            f"                </table>\n"
            f"            </td>\n"
            f"        </tr>\n"
            f"    </table>\n"
            f"</body>\n"
            f"</html>"
        )
        self._send_via_splitter(email, subject, body)

    def send_forgot_password_otp(self, email: str, otp: str):
        username = email.split("@")[0] if "@" in email else email
        subject = "OTP for Email Authentication"
        body = (
            f"<!DOCTYPE html>\n"
            f"<html>\n"
            f"<head>\n"
            f"    <meta charset=\"utf-8\">\n"
            f"    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            f"    <title>Email Authentication OTP</title>\n"
            f"</head>\n"
            f"<body style=\"margin: 0; padding: 0; background-color: #f7fafc; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;\">\n"
            f"    <table role=\"presentation\" cellpadding=\"0\" cellspacing=\"0\" width=\"100%\" style=\"background-color: #f7fafc; padding: 40px 0;\">\n"
            f"        <tr>\n"
            f"            <td align=\"center\">\n"
            f"                <table role=\"presentation\" cellpadding=\"0\" cellspacing=\"0\" width=\"600\" style=\"background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); border-collapse: separate; overflow: hidden;\">\n"
            f"                    <tr>\n"
            f"                        <td style=\"background-color: #5b0bb6cc; padding: 24px; text-align: center;\">\n"
            f"                            <h1 style=\"margin: 0; color: #ffffff; font-size: 22px; font-weight: 600; letter-spacing: 0.5px;\">Enforcement AI</h1>\n"
            f"                        </td>\n"
            f"                    </tr>\n"
            f"                    <tr>\n"
            f"                        <td style=\"padding: 40px 32px; color: #2d3748;\">\n"
            f"                            <p style=\"margin-top: 0; margin-bottom: 24px; font-size: 16px; line-height: 1.6; color: #1a202c; font-weight: 500;\">Dear {username},</p>\n"
            f"                            <p style=\"margin-bottom: 24px; font-size: 15px; line-height: 1.6; color: #4a5568;\">Kindly note your One-Time Password (OTP) for email authentication. Please use this code to complete your login verification:</p>\n"
            f"                            <div style=\"background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 20px; text-align: center; margin: 30px 0;\">\n"
            f"                                <div style=\"font-family: 'Courier New', Courier, monospace; font-size: 32px; font-weight: 700; color: #1a365d; letter-spacing: 4px;\">{otp}</div>\n"
            f"                                <div style=\"margin-top: 8px; font-size: 12px; color: #718096;\">Code is valid for the next {settings.OTP_EXPIRATION_MINUTES} minutes</div>\n"
            f"                            </div>\n"
            f"                            <p style=\"font-size: 13px; line-height: 1.5; color: #c53030; background-color: #fff5f5; border-left: 4px solid #f56565; padding: 12px 16px; margin: 24px 0; border-radius: 0 4px 4px 0;\">\n"
            f"                                <strong>Important Security Note:</strong> OTPs are secret and confidential. Do not disclose this code to anyone, including SURV Portal administrators.\n"
            f"                            </p>\n"
            f"                            <p style=\"margin-bottom: 0; font-size: 15px; line-height: 1.6; color: #4a5568;\">\n"
            f"                                Best regards,<br>\n"
            f"                                <span style=\"font-weight: 600; color: #1a365d;\">Enforcement AI Team</span>\n"
            f"                            </p>\n"
            f"                        </td>\n"
            f"                    </tr>\n"
            f"                    <tr>\n"
            f"                        <td style=\"background-color: #edf2f7; padding: 20px 32px; text-align: center; border-top: 1px solid #e2e8f0;\">\n"
            f"                            <p style=\"margin: 0; font-size: 11px; color: #718096; line-height: 1.4;\">*** This is an auto-generated email. Please do not reply to this message. ***</p>\n"
            f"                        </td>\n"
            f"                    </tr>\n"
            f"                </table>\n"
            f"            </td>\n"
            f"        </tr>\n"
            f"    </table>\n"
            f"</body>\n"
            f"</html>"
        )
        self._send_via_splitter(email, subject, body)



