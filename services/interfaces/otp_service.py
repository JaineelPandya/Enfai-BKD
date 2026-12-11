from abc import ABC, abstractmethod
from typing import Any

class OtpService(ABC):

    @abstractmethod
    def generate_login_otp(self, user: Any, is_resend: bool = False) -> tuple[str, str]:
        pass

    @abstractmethod
    def verify_otp(self, otp_id: str, otp: str) -> Any:
        pass