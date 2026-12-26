"""Download one pre-authorized private ZIP to a temporary bundle directory.

This never downloads directly from football-data.co.uk or fetches individual data sources.
The private bundle producer is responsible for current, permitted, independently checked inputs.
"""
import argparse
import io
import os
from pathlib import Path, PurePosixPath
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import ZipFile

from archive_forecasts import CODES

MAX_BYTES = 25 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def unpack(raw, output, season):
    allowed = {f'{league}/{name}' for league in CODES for name in (
        'fixtures.json', 'coverage.json', *(f'{y}.csv' for y in range(season, season-4, -1)))}
    with ZipFile(io.BytesIO(raw)) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        names = {entry.filename for entry in files}
        if names != allowed or len(files) != len(names) or sum(entry.file_size for entry in files) > MAX_BYTES:
            raise ValueError('Unexpected bundle files or size')
        # Never use extractall: only exact allowlisted names are materialized as regular files.
        for entry in files:
            target = output.joinpath(*PurePosixPath(entry.filename).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as out, archive.open(entry) as src:
                out.write(src.read(MAX_BYTES + 1))


def download(url):
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Expected an HTTPS private-bundle URL')
    if parsed.hostname.lower() == 'football-data.co.uk' or parsed.hostname.lower().endswith('.football-data.co.uk'):
        raise ValueError('Direct provider downloads are not enabled')
    with build_opener(NoRedirect()).open(url, timeout=30) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError('Bundle too large')
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        unpack(download(os.environ['ZIPYBETS_ARCHIVE_BUNDLE_URL']), args.output, args.season)
    except Exception:
        # A URL can contain a signed credential. Never print it, errors, or archive content.
        print('Brak poprawnego prywatnego pakietu danych; żaden zapis nie został uruchomiony.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
