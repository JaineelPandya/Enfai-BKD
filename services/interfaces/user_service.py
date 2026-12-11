from abc import ABC, abstractmethod

from schemas.user_request import UserRequest
from schemas.user_response import UserResponse


class UserService(ABC):

    @abstractmethod
    def create_user(self, request: UserRequest) -> UserResponse:
        pass

    @abstractmethod
    def get_active_users(self) -> list[UserResponse]:
        pass

    @abstractmethod
    def deactivate_user(self, user_id: str, updated_by: str = "SYSTEM") -> UserResponse:
        pass