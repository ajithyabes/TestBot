"""
utils/angel_auth.py — Phase 1: Angel One SmartAPI authentication.
Handles TOTP auto-login so you never enter OTP manually.
"""

import pyotp
from loguru import logger
from SmartApi import SmartConnect
from config.settings import (
    ANGEL_API_KEY, ANGEL_CLIENT_ID,
    ANGEL_PASSWORD, ANGEL_TOTP_SECRET
)


class AngelAuth:
    """Manages Angel One SmartAPI session with automatic TOTP login."""

    def __init__(self):
        self.smart_api  = SmartConnect(api_key=ANGEL_API_KEY)
        self.auth_token = None
        self.feed_token = None
        self.refresh_token = None

    def login(self) -> bool:
        """
        Log in to Angel One using TOTP (no manual OTP needed).
        Returns True on success, False on failure.
        """
        try:
            totp = pyotp.TOTP(ANGEL_TOTP_SECRET).now()
            logger.info(f"Generated TOTP: {totp}")

            data = self.smart_api.generateSession(
                clientCode=ANGEL_CLIENT_ID,
                password=ANGEL_PASSWORD,
                totp=totp
            )

            if data.get("status"):
                self.auth_token    = data["data"]["jwtToken"]
                self.refresh_token = data["data"]["refreshToken"]
                self.feed_token    = self.smart_api.getfeedToken()
                logger.success(f"Logged in as {ANGEL_CLIENT_ID}")
                return True
            else:
                logger.error(f"Login failed: {data.get('message', 'Unknown error')}")
                return False

        except Exception as e:
            logger.exception(f"Login exception: {e}")
            return False

    def logout(self):
        """Cleanly terminate the session."""
        try:
            self.smart_api.terminateSession(ANGEL_CLIENT_ID)
            logger.info("Session terminated.")
        except Exception as e:
            logger.warning(f"Logout error: {e}")

    def get_profile(self) -> dict:
        """Fetch and return the user profile."""
        return self.smart_api.getProfile(self.refresh_token)

    @property
    def api(self) -> SmartConnect:
        return self.smart_api
