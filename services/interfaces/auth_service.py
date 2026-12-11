from abc import ABC, abstractmethod
from typing import Optional
from fastapi import Response
from schemas.signin_request import SignInRequest
from schemas.signin_response import SignInResponse
from schemas.token_response import TokenResponse


class AuthService(ABC):

    @abstractmethod
    def signin(
        self,
        request: SignInRequest,
        response: Response,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> SignInResponse:
        pass

    @abstractmethod
    def verify_otp(
        self,
        otp_id: str,
        otp: str,
        response: Response,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> TokenResponse:
        pass

    @abstractmethod
    def refresh_token(
        self,
        refresh_token: str,
        response: Response
    ) -> TokenResponse:
        pass

    @abstractmethod
    def resend_otp(
        self,
        email: str,
        response: Response,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> SignInResponse:
        pass

    @abstractmethod
    def logout(self, response: Response) -> dict[str, str]:
        pass