from fastapi import Depends

from dependencies.repository_dependencies import get_user_repository
from repositories.user_repository import UserRepository

from services.impl.user_service_impl import UserServiceImpl
from services.interfaces.user_service import UserService


def get_user_service(
        user_repository: UserRepository = Depends(
            get_user_repository
        )
) -> UserService:

    return UserServiceImpl(
        user_repository
    )