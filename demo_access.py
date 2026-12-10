"""Password gate for the temporary shared demo, including API and asset routes."""
import base64
import binascii
import secrets

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import PlainTextResponse


class DemoAccessMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, username, password):
        super().__init__(app)
        if not username or len(password) < 16:
            raise ValueError('Shared demo requires a username and a password of at least 16 characters.')
        self.username=username.encode('utf-8')
        self.password=password.encode('utf-8')

    async def dispatch(self, request, call_next):
        valid=False
        authorization=request.headers.get('authorization','')
        try:
            scheme,encoded=authorization.split(' ',1)
            if scheme.lower()=='basic' and len(encoded)<4096:
                user,separator,password=base64.b64decode(encoded,validate=True).partition(b':')
                user_ok=secrets.compare_digest(user,self.username)
                password_ok=secrets.compare_digest(password,self.password)
                valid=bool(separator) and user_ok and password_ok
        except (ValueError,binascii.Error):
            pass
        if not valid:
            return PlainTextResponse('Demo login required.',status_code=401,headers={
                'WWW-Authenticate':'Basic realm="Inline demo", charset="UTF-8"',
                'Cache-Control':'no-store'})
        # Prevent a third-party website from using a browser's cached login to
        # trigger Gemini requests. Same-origin browser requests remain allowed.
        if request.method not in ('GET','HEAD','OPTIONS') and request.headers.get('sec-fetch-site')=='cross-site':
            return PlainTextResponse('Cross-site requests are not allowed.',status_code=403)
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['X-Content-Type-Options']='nosniff'
        return response
