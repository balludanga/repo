#!/usr/bin/env python3
"""
Check access token scopes for the service account with expanded scopes.

This requests the same expanded scopes temporarily used in `call_gemini()`
and queries `https://oauth2.googleapis.com/tokeninfo` to show non-sensitive
metadata including `scope`.
"""
import os
import json
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

import requests

SCOPES = [
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/cloud-platform.read-only",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/iam",
    "https://www.googleapis.com/auth/assistant",
]


def find_service_account_path():
    env_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
    if env_path:
        return env_path

    # Try backend/.env
    env_file = Path('backend/.env')
    if env_file.exists() and load_dotenv:
        load_dotenv(str(env_file))
        env_path = os.environ.get('GOOGLE_APPLICATION_CREDENTIALS')
        if env_path:
            return env_path

    # Fallback to common path
    fallback = Path('backend/service-account-template.json')
    if fallback.exists():
        return str(fallback)

    return None


def get_access_token(sa_path: str, scopes=SCOPES):
    from google.oauth2 import service_account
    from google.auth.transport.requests import Request as GoogleRequest

    creds = service_account.Credentials.from_service_account_file(
        sa_path, scopes=scopes
    )
    creds.refresh(GoogleRequest())
    if not creds.token:
        raise RuntimeError('Failed to obtain access token')
    return creds.token


def query_tokeninfo(token: str):
    url = 'https://oauth2.googleapis.com/tokeninfo'
    params = {'access_token': token}
    r = requests.get(url, params=params, timeout=15)
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, {'raw_text': r.text}


def main():
    sa_path = find_service_account_path()
    if not sa_path:
        print('ERROR: Could not find service account file. Set GOOGLE_APPLICATION_CREDENTIALS or place the file at backend/service-account-template.json')
        sys.exit(2)

    print('Using service account file:', sa_path)
    print('Requesting scopes:')
    for s in SCOPES:
        print(' -', s)

    try:
        token = get_access_token(sa_path)
    except Exception as e:
        print('ERROR obtaining access token:', str(e))
        sys.exit(3)

    status, info = query_tokeninfo(token)

    print('\nTokeninfo HTTP status:', status)

    safe_keys = ['scope', 'expires_in', 'email', 'audience', 'issued_to', 'error_description', 'error']
    safe_info = {k: info.get(k) for k in safe_keys if k in info}

    print('\nToken scopes and metadata:')
    print(json.dumps(safe_info, indent=2, ensure_ascii=False))

    if 'scope' in safe_info and safe_info['scope']:
        scopes = safe_info['scope'].split()
        print('\nParsed scopes:')
        for s in scopes:
            print(' -', s)

    if 'error' in info or 'error_description' in info:
        print('\nTokeninfo reported an error:')
        print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
