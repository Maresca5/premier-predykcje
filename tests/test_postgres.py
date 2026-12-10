"""Set ZIPY_TEST_PG_SOCKET to a private socket directory of a disposable local PostgreSQL on port 55439."""
import os
from urllib.parse import quote
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from streamlit.testing.v1 import AppTest
from forecast_store import ForecastDatabaseError, database_url, postgres_observation


class PostgresTests(unittest.TestCase):
    def test_invalid_configuration_redacts_dsn(self):
        with self.assertRaises(OSError) as exc:
            postgres_observation('invalid-test-password', 'test', '2099-01-01T00:00:00Z')
        self.assertNotIn('invalid-test-password', str(exc.exception))

    def test_strict_copy_snippet(self):
        uri = 'postgresql://demo:example@localhost/test?sslmode=require'
        self.assertEqual(database_url(f"psql '{uri}'"), uri)
        for value in (f"psql -d '{uri}'", f"psql '{uri}' extra", 'postgresql://'):
            with self.assertRaisesRegex(ForecastDatabaseError, 'format'):
                database_url(value)

    def test_sanitized_failure_categories(self):
        import psycopg
        uri = 'postgresql://demo:example@localhost/test'
        with patch('psycopg.connect', side_effect=psycopg.OperationalError(uri)) as connect:
            with self.assertRaisesRegex(ForecastDatabaseError, 'połączenia') as exc:
                postgres_observation(uri, 'test', '2099-01-01')
            self.assertNotIn(uri, str(exc.exception))
            self.assertNotIn('options', connect.call_args.kwargs)
        with patch('psycopg.connect') as connect:
            connect.return_value.__enter__.return_value.execute.side_effect = psycopg.Error(uri)
            with self.assertRaisesRegex(ForecastDatabaseError, 'operacji') as exc:
                postgres_observation(uri, 'test', '2099-01-01')
            self.assertNotIn(uri, str(exc.exception))

    @unittest.skipUnless(os.getenv('ZIPY_TEST_PG_SOCKET'), 'local PostgreSQL required')
    def test_racing_writes_and_application_readback(self):
        dsn = f"postgresql:///postgres?host={quote(os.environ['ZIPY_TEST_PG_SOCKET'], safe='')}&port=55439"
        fixture = str(uuid4())
        future = '2099-01-01T00:00:00Z'
        with ThreadPoolExecutor(max_workers=4) as executor:
            records = list(executor.map(lambda n: postgres_observation(dsn, fixture, future, {'goals': n}), range(4)))
        self.assertTrue(all(record == records[0] for record in records))
        self.assertIsNone(postgres_observation(dsn, str(uuid4()), '2000-01-01T00:00:00Z', {'goals': 0}))
        with patch.dict(os.environ, {'ZIPYBETS_FORECAST_DATABASE_URL': dsn}):
            for status in ('TIMED', 'FINISHED'):
                test = AppTest.from_string(f'from test_app import render_sample\nrender_sample({status!r})').run(timeout=30)
                self.assertFalse(test.exception)
            tables = [t.value for t in test.dataframe if 'Przed meczem' in t.value.columns]
            self.assertEqual(len(tables), 1)
            self.assertIn('%', tables[0].iloc[0]['Przed meczem'])
