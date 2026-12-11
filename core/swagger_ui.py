"""
Custom Swagger UI setup to serve local assets instead of relying on CDN.
This solves issues in restricted network environments where CDN access is blocked.
"""
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import os
from pathlib import Path

def setup_swagger_ui(app: FastAPI, static_dir: str = "swagger-ui") -> None:
    """
    Configure FastAPI to serve Swagger UI with local assets.

    Args:
        app: FastAPI application instance
        static_dir: Directory to store Swagger UI static files
    """
    # Get absolute path to static directory
    static_path = Path(static_dir).absolute()

    # Check if Swagger UI assets exist
    _ensure_swagger_assets(static_path)

    # Mount static files
    app.mount(
        f"/{static_dir}",
        StaticFiles(directory=static_dir),
        name="swagger-ui-static"
    )

    # Override the default docs URL to use local assets
    @app.get("/docs", include_in_schema=False)
    async def custom_swagger_ui_html():
        return HTMLResponse(
            """
            <!DOCTYPE html>
            <html>
            <head>
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <link type="text/css" rel="stylesheet" href="/swagger-ui/swagger-ui.css">
            <link rel="shortcut icon" href="https://fastapi.tiangolo.com/img/favicon.png">
            <title>SEBI Regulatory Search - Swagger UI</title>
            </head>
            <body>
            <div id="swagger-ui"></div>
            <script src="/swagger-ui/swagger-ui-bundle.js"></script>
            <script>
            const ui = SwaggerUIBundle({
                url: '/openapi.json',
                dom_id: '#swagger-ui',
                layout: 'BaseLayout',
                deepLinking: true,
                showExtensions: true,
                showCommonExtensions: true,
                presets: [
                    SwaggerUIBundle.presets.apis,
                    SwaggerUIBundle.SwaggerUIStandalonePreset
                ],
                oauth2RedirectUrl: window.location.origin + '/docs/oauth2-redirect',
            });
            </script>
            </body>
            </html>
            """
        )

def _ensure_swagger_assets(static_path: Path) -> None:
    """
    Ensure Swagger UI assets are available locally.
    """
    required_files = [
        "swagger-ui.css",
        "swagger-ui-bundle.js",
        "swagger-ui-standalone-preset.js"
    ]

    missing_files = [f for f in required_files if not (static_path / f).exists()]

    if missing_files:
        print(f"Warning: Swagger UI assets missing: {missing_files}")
        print(f"Expected location: {static_path}")
        print("Please ensure these files are present in the swagger-ui directory")
        raise FileNotFoundError(f"Missing Swagger UI assets: {missing_files}")