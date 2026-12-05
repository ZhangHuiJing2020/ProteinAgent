"""Optional shared demo login. Put public access behind an HTTPS reverse proxy."""
import base64
import binascii
import os
import secrets
from urllib.parse import urlsplit
from starlette.responses import JSONResponse

def validate_access_config():
    password = os.getenv('EVOLVE_PASSWORD','')
    if os.getenv('EVOLVE_REQUIRE_AUTH') == '1' and not password:
        raise ValueError('EVOLVE_REQUIRE_AUTH=1 requires EVOLVE_PASSWORD; refusing unauthenticated deployment.')
    if password and not os.getenv('EVOLVE_USERNAME','researcher'):
        raise ValueError('EVOLVE_USERNAME cannot be empty when authentication is enabled.')

async def access_control(request, call_next):
    # Minimal probe only. Everything else, including static assets/docs/exports, is protected.
    if request.url.path == '/api/health' and request.method in ('GET','HEAD'):
        return await call_next(request)
    try:
        validate_access_config()
    except ValueError:
        return JSONResponse({'detail':'Access configuration is incomplete.'},status_code=503)
    password = os.getenv('EVOLVE_PASSWORD','')
    if password:
        expected_user = os.getenv('EVOLVE_USERNAME','researcher')
        username, provided = '', ''
        try:
            scheme, encoded = request.headers.get('authorization','').split(' ',1)
            if scheme.lower() == 'basic':
                username, provided = base64.b64decode(encoded,validate=True).decode('utf-8').split(':',1)
        except (ValueError,UnicodeError,binascii.Error):
            pass
        user_ok = secrets.compare_digest(username.encode(),expected_user.encode())
        password_ok = secrets.compare_digest(provided.encode(),password.encode())
        if not (user_ok and password_ok):
            return JSONResponse({'detail':'Login required.'},status_code=401,
                                headers={'WWW-Authenticate':'Basic realm="EvolveLab", charset="UTF-8"',
                                         'Cache-Control':'no-store'})
        # Browsers automatically attach Basic credentials; reject cross-origin writes.
        if request.method not in ('GET','HEAD','OPTIONS'):
            origin = request.headers.get('origin')
            fetch_site = request.headers.get('sec-fetch-site')
            if fetch_site == 'cross-site' or (origin and urlsplit(origin).netloc != request.headers.get('host')):
                return JSONResponse({'detail':'Cross-origin operation rejected.'},status_code=403)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Referrer-Policy'] = 'same-origin'
    if password:
        response.headers['Cache-Control'] = 'no-store'
    return response
