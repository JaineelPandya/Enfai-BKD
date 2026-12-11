from pydantic import BaseModel


class VerifyOtpRequest(BaseModel):
    otp: str