from fastapi import APIRouter
from fastapi import Depends
from fastapi import status

from schemas.user_request import UserRequest
from schemas.user_response import UserResponse

from dependencies.user_dependencies import get_user_service
from services.interfaces.user_service import UserService
from dependencies.auth_dependencies import get_current_user
from models.enf_user import User

router = APIRouter(
    prefix="/users",
    tags=["Users"]
)


@router.post(
    "",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def create_user(
        request: UserRequest,
        user_service: UserService = Depends(
            get_user_service
        )
):

    return user_service.create_user(request)


@router.get(
    "/me",
    response_model=UserResponse
)
def get_current_logged_in_user(
        current_user: User = Depends(get_current_user)
):
    """
    Individually protected endpoint.
    """
    return UserResponse(
        user_id=current_user.user_id,
        first_name=current_user.first_name,
        last_name=current_user.last_name,
        email=current_user.email,
        phone_number=current_user.phone_number,
        status=current_user.status
    )


@router.get(
    "/active",
    response_model=list[UserResponse],
    summary="Get all active users",
    description="Fetches a list of all active users in the system."
)
def get_active_users(
        user_service: UserService = Depends(get_user_service)
):
    return user_service.get_active_users()


@router.get(
    "",
    response_model=list[UserResponse],
    summary="Get all active users",
    description="Fetches a list of all active users in the system."
)
def get_all_active_users(
        user_service: UserService = Depends(get_user_service)
):
    return user_service.get_active_users()


@router.put(
    "/{user_id}/deactivate",
    response_model=UserResponse,
    summary="Deactivate user (Soft Delete)",
    description="Soft deletes / deactivates a user by setting their status to INACTIVE."
)
def deactivate_user(
        user_id: str,
        user_service: UserService = Depends(get_user_service)
):
    return user_service.deactivate_user(user_id)


@router.delete(
    "/{user_id}",
    response_model=UserResponse,
    summary="Soft delete user",
    description="Soft deletes / deactivates a user from the user table without hard deleting."
)
def soft_delete_user(
        user_id: str,
        user_service: UserService = Depends(get_user_service)
):
    return user_service.deactivate_user(user_id)