from fastapi import Depends

from dependencies.repository_dependencies import *

from services.impl.captcha_service_impl import CaptchaServiceImpl
from services.impl.otp_service_impl import OtpServiceImpl
from services.impl.email_service_factory import EmailServiceFactory

from services.interfaces.captcha_service import CaptchaService
from services.interfaces.otp_service import OtpService
from services.interfaces.email_service import EmailService

from services.impl.jwt_service_impl import JwtServiceImpl

from services.interfaces.jwt_service import JwtService
from services.interfaces.ldap_service import LDAPService
from services.impl.ldap_service_impl import LDAPServiceImpl


def get_captcha_service(
        captcha_repository=Depends(get_captcha_repository)
) -> CaptchaService:

    return CaptchaServiceImpl(captcha_repository)


def get_otp_service(
        otp_repository=Depends(get_otp_repository)
) -> OtpService:

    return OtpServiceImpl(otp_repository)


def get_email_service() -> EmailService:

    return EmailServiceFactory.get_service()


def get_jwt_service() -> JwtService:

    return JwtServiceImpl()


def get_ldap_service() -> LDAPService:
    return LDAPServiceImpl()