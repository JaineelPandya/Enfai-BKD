from abc import ABC, abstractmethod
from typing import Any


class CaptchaService(ABC):

    @abstractmethod
    def generate_captcha(self, client_ip: str) -> dict[str, Any]:
        """
        Generate captcha image and persist it.
        """
        pass

    @abstractmethod
    def validate(
        self,
        captcha_id: str,
        captcha_value: str
    ) -> bool:
        """
        Validate captcha entered by the user.
        """
        pass

    @abstractmethod
    def mark_verified(
        self,
        captcha_id: str
    ):
        """
        Mark captcha as verified.
        """
        pass