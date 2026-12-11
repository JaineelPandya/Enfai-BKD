from fastapi import APIRouter, Depends, Response, Request

from schemas.signin_request import SignInRequest
from schemas.signin_response import SignInResponse
from dependencies.auth_dependencies import get_auth_service
from services.interfaces.auth_service import AuthService
from schemas.verify_otp_request import VerifyOtpRequest

from schemas.token_response import TokenResponse
from exceptions.custom_exception import AuthenticationException
from schemas.resend_otp_request import ResendOtpRequest


router = APIRouter()


@router.post(
    "/signin",
    response_model=SignInResponse
)
def signin(
        request: SignInRequest,
        response: Response,
        fastapi_req: Request,
        auth_service: AuthService = Depends(get_auth_service)
):
    client_ip = fastapi_req.client.host if fastapi_req.client else None
    user_agent = fastapi_req.headers.get("user-agent")
    return auth_service.signin(
        request=request,
        response=response,
        client_ip=client_ip,
        user_agent=user_agent
    )


@router.post(
    "/verify-otp",
    response_model=TokenResponse
)
def verify_otp(
    request: VerifyOtpRequest,
    response: Response,
    fastapi_req: Request,
    auth_service: AuthService = Depends(get_auth_service)
):
    client_ip = fastapi_req.client.host if fastapi_req.client else None
    user_agent = fastapi_req.headers.get("user-agent")
    otp_id = fastapi_req.cookies.get("otp_id")
    if not otp_id:
        raise AuthenticationException("OTP session expired or invalid")
    return auth_service.verify_otp(
        otp_id=otp_id,
        otp=request.otp,
        response=response,
        client_ip=client_ip,
        user_agent=user_agent
    )


@router.post(
    "/refresh",
    response_model=TokenResponse
)
def refresh_token(
    fastapi_req: Request,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service)
):
    refresh_token = fastapi_req.cookies.get("refresh_token")
    if not refresh_token:
        raise AuthenticationException("Refresh token missing")
    return auth_service.refresh_token(refresh_token, response)

@router.post(
    "/resend-otp",
    response_model=SignInResponse
)
def resend_otp(
    request: ResendOtpRequest,
    response: Response,
    fastapi_req: Request,
    auth_service: AuthService = Depends(get_auth_service)
):
    client_ip = fastapi_req.client.host if fastapi_req.client else None
    user_agent = fastapi_req.headers.get("user-agent")
    return auth_service.resend_otp(
        email=request.email,
        response=response,
        client_ip=client_ip,
        user_agent=user_agent
    )

@router.post("/logout")
def logout(
    response: Response,
    auth_service: AuthService = Depends(get_auth_service)
):
    return auth_service.logout(response)