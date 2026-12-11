from fastapi import Depends

from dependencies.repository_dependencies import get_captcha_repository

from repositories.captcha_repository import CaptchaRepository

from services.interfaces.captcha_service import CaptchaService
from services.impl.captcha_service_impl import CaptchaServiceImpl


def get_captcha_service(
    repository: CaptchaRepository = Depends(get_captcha_repository)
) -> CaptchaService:

    return CaptchaServiceImpl(repository)