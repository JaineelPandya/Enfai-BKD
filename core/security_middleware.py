from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Injects standard security headers into all HTTP responses.
    This includes Strict-Transport-Security, X-Frame-Options, X-Content-Type-Options,
    and Content-Security-Policy.
    """
    async def dispatch(self, request: Request, call_next) -> Response:
        response: Response = await call_next(request)

        if request.url.path in ["/docs","/redoc","/openapi.json"]:
            return response
        
        # Enforce HTTPS (HSTS)
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        
        # Prevent clickjacking
        response.headers["X-Frame-Options"] = "DENY"
        
        # Prevent MIME-sniffing
        response.headers["X-Content-Type-Options"] = "nosniff"
        
        # Basic Content Security Policy for the API
        response.headers["Content-Security-Policy"] = "default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'"
        
        # XSS Protection (legacy, but sometimes still required by scanners)
        response.headers["X-XSS-Protection"] = "1; mode=block"

        return response
