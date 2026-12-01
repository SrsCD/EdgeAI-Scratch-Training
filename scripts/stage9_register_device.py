"""Generate a device bearer token and its SHA-256 hash for one-time registration."""
import hashlib
import secrets

token = secrets.token_urlsafe(48)
print("Device token (set EDGEAI_DEVICE_TOKEN privately):", token)
print("SHA-256 hash (insert into private.device_credentials):", hashlib.sha256(token.encode()).hexdigest())
