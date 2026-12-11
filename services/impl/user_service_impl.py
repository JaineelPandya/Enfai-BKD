import uuid
from datetime import datetime, timezone


from schemas.user_request import UserRequest
from schemas.user_response import UserResponse
from models.enf_user import User
from services.interfaces.user_service import UserService
from exceptions.custom_exception import ValidationException, ResourceNotFoundException
from utils.password_encoder import PasswordEncoder


class UserServiceImpl(UserService):

    def __init__(self, user_repository):
        self.user_repository = user_repository

    def create_user(
            self,
            request: UserRequest
    ) -> UserResponse:

        existing = self.user_repository.find_by_email(
            request.email
        )

        if existing:
            if existing.status == "INACTIVE":
                activated_user = self.user_repository.activate(existing, updated_by="SYSTEM")
                return UserResponse(
                    user_id=activated_user.user_id,
                    first_name=activated_user.first_name,
                    last_name=activated_user.last_name,
                    email=activated_user.email,
                    phone_number=activated_user.phone_number,
                    status=activated_user.status
                )
            raise ValidationException(
                "Email already registered."
            )

        password_hash = PasswordEncoder.encode(request.password)

        try:
            from zoneinfo import ZoneInfo
            now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        except Exception:
            now = datetime.now()

        user = User(
            user_id=str(uuid.uuid4()),
            first_name=request.first_name,
            last_name=request.last_name,
            email=request.email,
            phone_number=request.phone_number,
            password_hash=password_hash,
            status="ACTIVE",
            failed_login_count=0,
            # created_dt=datetime.now(timezone.utc),
            created_dt=now,
            created_by="SYSTEM"
        )

        saved = self.user_repository.save(user)

        return UserResponse(
            user_id=saved.user_id,
            first_name=saved.first_name,
            last_name=saved.last_name,
            email=saved.email,
            phone_number=saved.phone_number,
            status=saved.status
        )

    def get_active_users(self) -> list[UserResponse]:
        users = self.user_repository.find_all_active()
        return [
            UserResponse(
                user_id=u.user_id,
                first_name=u.first_name,
                last_name=u.last_name,
                email=u.email,
                phone_number=u.phone_number,
                status=u.status
            )
            for u in users
        ]

    def deactivate_user(
            self,
            user_id: str,
            updated_by: str = "SYSTEM"
    ) -> UserResponse:
        user = self.user_repository.find_by_user_id(user_id)
        if not user:
            raise ResourceNotFoundException(
                f"User with ID '{user_id}' not found."
            )

        deactivated_user = self.user_repository.deactivate(
            user,
            updated_by=updated_by
        )

        return UserResponse(
            user_id=deactivated_user.user_id,
            first_name=deactivated_user.first_name,
            last_name=deactivated_user.last_name,
            email=deactivated_user.email,
            phone_number=deactivated_user.phone_number,
            status=deactivated_user.status
        )

