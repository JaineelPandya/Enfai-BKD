import os

from fastapi import Depends, Request

from config.settings import settings

from dependencies.repository_dependencies import (
    get_user_repository,
    get_session_repository,
    get_login_audit_repository,
)
from dependencies.service_dependencies import (
    get_captcha_service,
    get_otp_service,
    get_email_service,
    get_jwt_service,
    get_ldap_service,
)

from services.impl.auth_service_impl import AuthServiceImpl
from services.interfaces.auth_service import AuthService
from services.interfaces.jwt_service import JwtService
from services.interfaces.ldap_service import LDAPService
from repositories.user_repository import UserRepository
from models.enf_user import User
from exceptions.custom_exception import AuthenticationException

def get_auth_service(
    user_repository=Depends(get_user_repository),
    otp_service=Depends(get_otp_service),
    email_service=Depends(get_email_service),
    jwt_service=Depends(get_jwt_service),
    session_repository=Depends(get_session_repository),
    captcha_service=Depends(get_captcha_service),
    ldap_service=Depends(get_ldap_service),
    login_audit_repository=Depends(get_login_audit_repository),
) -> AuthService:

    return AuthServiceImpl(
        user_repository=user_repository,
        otp_service=otp_service,
        email_service=email_service,
        jwt_service=jwt_service,
        session_repository=session_repository,
        captcha_service=captcha_service,
        ldap_service=ldap_service,
        login_audit_repository=login_audit_repository,
    )

from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security=HTTPBearer(auto_error=False)

def get_current_user(
    request: Request,
    auth_header: HTTPAuthorizationCredentials = Depends(security),
    jwt_service: JwtService = Depends(get_jwt_service),
    user_repository: UserRepository = Depends(get_user_repository),
) -> User:
    """
    FastAPI dependency that validates the HttpOnly access_token cookie and returns the
    authenticated User ORM object.
    """
    # token = request.cookies.get("access_token")
    token = None
    if auth_header:
        token = auth_header.credentials

    if not token:
        token = request.cookies.get("access_token")

    if not token:
        import logging
        logging.getLogger(__name__).error("No access_token cookie found in request!")
        raise AuthenticationException(
            "Authentication required. Please sign in to access this resource.",
            error_code="AUTH-401"
        )

    try:
        payload = jwt_service.verify(token)
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"JWT Verification failed: {e}")
        raise AuthenticationException(
            "Invalid or expired access token. Please sign in again.",
            error_code="AUTH-401"
        )

    if not isinstance(payload, dict):
        raise AuthenticationException(
            "Invalid token format. Please sign in again.",
            error_code="AUTH-401"
        )

    if payload.get("type") != "ACCESS":
        raise AuthenticationException(
            "Invalid token type. Please sign in again.",
            error_code="AUTH-401"
        )

    user_id = payload.get("sub")
    if not isinstance(user_id, str) or not user_id:
        raise AuthenticationException(
            "Invalid token payload. Please sign in again.",
            error_code="AUTH-401"
        )

    user = user_repository.find_by_user_id(user_id)
    if user is None:
        raise AuthenticationException(
            "User not found. Please contact support.",
            error_code="AUTH-401"
        )

    if user.status != "ACTIVE":
        raise AuthenticationException(
            f"Account is {user.status.lower()}. Please contact support.",
            error_code="AUTH-401"
        )

    return user


def get_search_user(
    request: Request,
    auth_header: HTTPAuthorizationCredentials = Depends(security),
    jwt_service: JwtService = Depends(get_jwt_service),
    user_repository: UserRepository = Depends(get_user_repository),
) -> User | None:
    # Allow guest search only when explicitly enabled on a loopback server.
    loopback_hosts = {"127.0.0.1", "::1"}
    if (
        os.environ.get("ALLOW_LOCAL_GUEST_SEARCH") == "1"
        and settings.api_host in loopback_hosts
        and request.client
        and request.client.host in loopback_hosts
        and not request.headers.get("authorization")
        and not request.cookies.get("access_token")
    ):
        return None

    return get_current_user(request, auth_header, jwt_service, user_repository)
