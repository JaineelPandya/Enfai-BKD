from fastapi import APIRouter, Depends, Request
from dependencies.captcha_dependencies import get_captcha_service
from services.interfaces.captcha_service import CaptchaService

router = APIRouter()

@router.get("/generate")
def generate_captcha(
    request: Request,
    captcha_service: CaptchaService = Depends(get_captcha_service)
):
    client_ip = request.client.host if request.client else "127.0.0.1"
    return captcha_service.generate_captcha(client_ip)