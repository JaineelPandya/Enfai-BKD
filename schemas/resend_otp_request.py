from pydantic import BaseModel

class ResendOtpRequest(BaseModel):
    email: str
