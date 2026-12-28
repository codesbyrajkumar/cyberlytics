
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, SecretStr

from cyberlytics.security.auth import (
    AuthStore,
    AuthenticationError,
)

from cyberlytics.explainability.service import (
    ExplanationService,
)


class LoginRequest(BaseModel):

    username: str = Field(min_length=3, max_length=64)
    password: SecretStr


class UserCreateRequest(BaseModel):

    username: str = Field(min_length=3, max_length=64)
    password: SecretStr
    role: Literal["admin", "analyst"] = "analyst"


def create_app(
    auth_store: AuthStore,
    storage_root,
    prediction_service=None,
    intelligence_repository=None,
    audit_path=None,
    anomaly_service=None,
    research_service=None,
    risk_engine=None,
    correlation_engine=None,
):

    app = FastAPI(
        title="Cyberlytics API",
        description="AI-powered defensive cyber threat intelligence",
        version="0.1.0",
    )

    explanation_service = ExplanationService(storage_root)

    bearer = HTTPBearer(auto_error=False)

    def current_user(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ):

        unauthorized = HTTPException(
            status_code=401,
            detail="Invalid or missing credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

        if credentials is None:
            raise unauthorized

        try:

            return auth_store.verify_token(
                credentials.credentials
            )

        except AuthenticationError:

            raise unauthorized

    def administrator(user=Depends(current_user)):

        if user["role"] != "admin":

            raise HTTPException(
                status_code=403,
                detail="Administrator access required",
            )

        return user

    @app.get("/health")
    def health():

        return {
            "status": "healthy",
            "service": "Cyberlytics",
            "version": "0.1.0",
        }

    @app.post("/api/v1/auth/token")
    def login(request: LoginRequest):

        token = auth_store.authenticate(
            request.username,
            request.password.get_secret_value(),
        )

        if token is None:

            raise HTTPException(
                status_code=401,
                detail="Invalid credentials",
            )

        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": auth_store.token_minutes * 60,
        }

    @app.get("/api/v1/auth/me")
    def me(user=Depends(current_user)):
        return user

    @app.post("/api/v1/admin/users", status_code=201)
    def create_user(
        request: UserCreateRequest,
        admin=Depends(administrator),
    ):

        try:

            return auth_store.create_user(
                request.username,
                request.password.get_secret_value(),
                request.role,
            )

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error),
            )

    @app.get("/api/v1/models")
    def list_models(user=Depends(current_user)):

        return {
            "models": explanation_service.list_models()
        }

    @app.get("/api/v1/explanations/{model_id}")
    def explanation(
        model_id: str,
        user=Depends(current_user),
    ):

        try:

            return explanation_service.get_report(model_id)

        except KeyError:

            raise HTTPException(
                status_code=404,
                detail="Model not found",
            )

        except (OSError, ValueError):

            raise HTTPException(
                status_code=503,
                detail="Explanation report unavailable",
            )

    from cyberlytics.api.data_routes import build_data_router

    app.include_router(build_data_router(
        current_user=current_user,
        prediction_service=prediction_service,
        intelligence_repository=intelligence_repository,
    ))

    from cyberlytics.security.middleware import (
        LocalSecurityMiddleware,
    )

    app.add_middleware(
        LocalSecurityMiddleware,
        audit_path=audit_path,
        request_limit=120,
        login_limit=15,
        max_body_bytes=1048576,
    )

    from cyberlytics.api.advanced_routes import build_advanced_router

    app.include_router(build_advanced_router(
        current_user=current_user,
        storage_root=storage_root,
        anomaly_service=anomaly_service,
        research_service=research_service,
        risk_engine=risk_engine,
        correlation_engine=correlation_engine,
        intelligence_repository=intelligence_repository,
    ))

    from cyberlytics.api.dashboard_routes import build_dashboard_router

    app.include_router(
        build_dashboard_router(current_user, storage_root)
    )

    return app

