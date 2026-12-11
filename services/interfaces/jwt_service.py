from abc import ABC, abstractmethod


class JwtService(ABC):

    @abstractmethod
    def generate_access_token(self, user, access_jti) -> str:
        pass

    @abstractmethod
    def generate_refresh_token(self, user, refresh_jti) -> str:
        pass

    @abstractmethod
    def extract_jti(self, token):
        pass

    @abstractmethod
    def verify(self, token: str) -> dict:
        pass

    @abstractmethod
    def extract_email(self, token):
        pass

    @abstractmethod
    def verify_access_token_and_extract_username(self, token: str) -> str:
        """
        Verifies the access token. 
        If expired or invalid, raises AuthenticationException (401).
        If valid, extracts and returns the username/email.
        """
        pass