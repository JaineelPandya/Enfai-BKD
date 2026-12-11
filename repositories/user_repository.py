from sqlalchemy.orm import Session

from models.enf_user import User


class UserRepository:

    def __init__(self, db: Session):
        self.db = db

    def find_by_email(self, email: str):
        return (
            self.db.query(User)
            .filter(User.email == email)
            .first()
        )

    def find_by_username_or_email(self, identifier: str):
        """
        Looks up user by email matching identifier exactly, or matching
        the username prefix of the email.
        """
        if "@" in identifier:
            return (
                self.db.query(User)
                .filter(User.email == identifier)
                .first()
            )
        else:
            return (
                self.db.query(User)
                .filter(User.email.like(f"{identifier}@%"))
                .first()
            )

    def find_by_user_id(self, user_id: str):
        return (
            self.db.query(User)
            .filter(User.user_id == user_id)
            .first()
        )

    def save(self, user: User):
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)
        return user

    def update(self):
        self.db.commit()

    def find_all_active(self):
        return (
            self.db.query(User)
            .filter(User.status == "ACTIVE")
            .all()
        )

    def deactivate(self, user: User, updated_by: str = "SYSTEM"):
        from datetime import datetime
        try:
            from zoneinfo import ZoneInfo
            now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        except Exception:
            now = datetime.now()
        user.status = "INACTIVE"
        user.status_changed_dt = now
        user.updated_dt = now
        user.updated_by = updated_by
        self.db.commit()
        self.db.refresh(user)
        return user

    def delete(self, user: User):
        self.db.delete(user)
        self.db.commit()


    def activate(self, user: User, updated_by: str = "SYSTEM"):
        from datetime import datetime
        try:
            from zoneinfo import ZoneInfo
            now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        except Exception:
            now = datetime.now()
        user.status = "ACTIVE"
        user.status_changed_dt = now
        user.updated_dt = now
        user.updated_by = updated_by
        self.db.commit()
        self.db.refresh(user)
        return user