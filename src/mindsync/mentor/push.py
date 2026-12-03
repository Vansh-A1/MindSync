"""Opt-in Web Push. Payloads contain no health readings, profile IDs or tickets."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import Field, field_validator
from .models import Model


class PushSubscription(Model):
    endpoint: str = Field(max_length=2000)
    keys: dict[str, str]

    @field_validator('endpoint')
    @classmethod
    def public_push_service(cls, value):
        url = urlsplit(value)
        # Exact public push-service hosts prevent this API becoming an SSRF tool.
        if (url.scheme != 'https' or url.hostname not in {
                'fcm.googleapis.com', 'updates.push.services.mozilla.com', 'web.push.apple.com'}
                or url.username or url.password or url.port not in {None,443} or url.fragment):
            raise ValueError('Use a subscription from a supported public browser push service')
        return value

    @field_validator('keys')
    @classmethod
    def encryption_keys(cls, value):
        if set(value) != {'p256dh','auth'}:
            raise ValueError('Missing subscription encryption keys')
        try:
            public, auth = (base64.urlsafe_b64decode(value[k]+'='*(-len(value[k])%4)) for k in ['p256dh','auth'])
            if len(auth) != 16:
                raise ValueError()
            ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(),public)
        except (ValueError,TypeError):
            raise ValueError('Invalid subscription encryption keys') from None
        return value


class PushDelivery:
    def __init__(self, key_path, subject):
        if not subject or not subject.startswith(('mailto:','https://')):
            raise ValueError('Configure a VAPID contact URI before enabling Web Push')
        from pywebpush import webpush
        self.sender, self.subject = webpush, subject
        self.path = Path(key_path)
        if not self.path.exists():
            key = ec.generate_private_key(ec.SECP256R1())
            value = key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption())
            fd = os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'wb') as out:
                out.write(value)
        self.path.chmod(0o600)
        key = serialization.load_pem_private_key(self.path.read_bytes(),password=None)
        point = key.public_key().public_bytes(serialization.Encoding.X962,serialization.PublicFormat.UncompressedPoint)
        self.public_key = base64.urlsafe_b64encode(point).rstrip(b'=').decode()

    def send(self, subscription):
        # Never let endpoint HTTP redirects reach arbitrary internal destinations.
        import requests
        class NoRedirectSession(requests.Session):
            def request(self, *args, **kwargs):
                kwargs['allow_redirects'] = False
                return super().request(*args, **kwargs)
        with NoRedirectSession() as session:
            response = self.sender(subscription_info=subscription,
                data=json.dumps({'title':'MindSync is checking in','body':'An optional private check-in is available. Open MindSync to answer.'}),
                vapid_private_key=str(self.path),vapid_claims={'sub':self.subject},ttl=60,timeout=5,
                requests_session=session)
            if not 200 <= response.status_code < 300:
                raise RuntimeError('Push service did not accept the notification')
