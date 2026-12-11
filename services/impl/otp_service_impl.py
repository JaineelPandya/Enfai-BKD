import uuid
import random
import string
import logging
from datetime import datetime, timedelta, timezone

from config.ldap_config import settings
from models.enf_otp_txn import Otp
from services.interfaces.otp_service import OtpService
from utils.password_encoder import PasswordEncoder
from exceptions.custom_exception import MaxRetryExceededException, AuthenticationException

logger = logging.getLogger(__name__)


class OtpServiceImpl(OtpService):
    """
    Production-grade OTP Service with brute-force protection, replay protection,
    dynamic expiry, and configurable lengths.
    """

    def __init__(self, otp_repository):
        self.otp_repository = otp_repository

    def generate_login_otp(self, user, is_resend: bool = False) -> tuple[str, str]:
        # 1. 2-minute cooldown check (ONLY for resend)
        if is_resend:
            latest_otp = self.otp_repository.find_latest_otp(user.user_id)
            latest_otp_created_dt = latest_otp.created_dt.replace(tzinfo=timezone.utc) if latest_otp.created_dt.tzinfo is None else latest_otp.created_dt
            if latest_otp and latest_otp_created_dt > datetime.now(timezone.utc) - timedelta(minutes=2):
                raise AuthenticationException("Please wait 2 minutes before requesting a new OTP.")

        # 2. 3-OTP limit in 15 minutes
        time_15_mins_ago = datetime.now(timezone.utc) - timedelta(minutes=15)
        if user.status_changed_dt:
            status_changed_dt = user.status_changed_dt.replace(tzinfo=timezone.utc) if user.status_changed_dt.tzinfo is None else user.status_changed_dt
            if status_changed_dt > time_15_mins_ago:
                since = status_changed_dt
            else:
                since = time_15_mins_ago
        else:
            since = time_15_mins_ago

        recent_count = self.otp_repository.count_recent_otps(user.user_id, since)
        if recent_count >= 3:
            raise MaxRetryExceededException(user_id=user.user_id)

        # Generate dynamic numeric OTP code of configured length
        otp_length = settings.OTP_LENGTH
        otp = "".join(random.choices(string.digits, k=otp_length))
        otp_id = str(uuid.uuid4())

        expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.OTP_EXPIRATION_MINUTES)

        otp_entity = Otp(
            otp_id=otp_id,
            user_id=user.user_id,
            otp_hash=PasswordEncoder.encode(otp),
            otp_type="LOGIN",
            retry_count=0,
            max_retry_count=settings.OTP_MAX_RETRY,
            is_verified=0,
            created_dt=datetime.now(timezone.utc),
            expires_at=expires_at
        )

        self.otp_repository.save(otp_entity)
        logger.info("OtpService: Generated OTP transaction ID %s for user ID %s (expires at %s)", otp_id, user.user_id, expires_at)
        return otp, otp_id

    def verify_otp(self, otp_id: str, otp: str) -> Otp | None:
        # Note: self.otp_repository.find_by_otp_id only returns unverified OTP records
        otp_txn = self.otp_repository.find_by_otp_id(otp_id)

        if otp_txn is None:
            logger.warning("OtpService: OTP transaction %s not found or already verified (replay attempt)", otp_id)
            return None

        # Expiry Check
        otp_expires_at = otp_txn.expires_at.replace(tzinfo=timezone.utc) if otp_txn.expires_at.tzinfo is None else otp_txn.expires_at
        if otp_expires_at < datetime.now(timezone.utc):
            logger.warning("OtpService: OTP transaction %s has expired", otp_id)
            return None

        # Brute Force / Max Retry Check
        if otp_txn.retry_count >= otp_txn.max_retry_count:
            logger.warning("OtpService: OTP transaction %s exceeded max retry count", otp_id)
            raise MaxRetryExceededException(user_id=otp_txn.user_id)

        # Verify Hash
        if not PasswordEncoder.matches(otp, otp_txn.otp_hash):
            otp_txn.retry_count += 1
            self.otp_repository.update(otp_txn)
            logger.warning("OtpService: OTP verification failed for txn %s. Incrementing retry count to %d/%d", 
                           otp_id, otp_txn.retry_count, otp_txn.max_retry_count)
            if otp_txn.retry_count >= otp_txn.max_retry_count:
                raise MaxRetryExceededException(user_id=otp_txn.user_id)
            return None

        # Mark OTP as verified (automatically invalidates/prevents replay attacks)
        self.otp_repository.mark_verified(otp_txn)
        logger.info("OtpService: OTP transaction %s verified successfully", otp_id)
        return otp_txn