from pydantic import BaseModel


class TokenResponse(BaseModel):
    message: str = "Tokens have been set securely in cookies."
    token_type: str = "Bearer"