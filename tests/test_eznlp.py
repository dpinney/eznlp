"""Run the wrapper tests without downloading models or making web requests."""
from email.message import Message
from io import BytesIO
import sys
import unittest
from unittest.mock import Mock, patch

with patch.dict(sys.modules, ktrain=Mock(), requests=Mock(), textract=Mock()):
    import eznlp


class TextTests(unittest.TestCase):
    def test_file_bytes_are_decoded_and_strings_are_unchanged(self):
        text = 'Málaga – 東京\nSecond line'
        for payload in (text.encode('utf-8'), text.encode('utf-8-sig'), text):
            with self.subTest(payload=payload), patch.object(
                    eznlp.textract, 'process', return_value=payload) as extract:
                self.assertEqual(eznlp.get_text('sample.txt'), text)
                extract.assert_called_once_with('sample.txt')

    def test_response_encoding_and_closure(self):
        for content_type, encoding, expected in [
                ('text/plain', 'utf-8-sig', 'A\ncafé'),
                ('text/plain; charset=UTF-8', 'utf-8-sig', 'First word'),
                ('text/plain; charset=utf-8', 'utf-8', 'Orange\t茶'),
                ('text/plain; charset=iso-8859-1', 'latin-1', 'Olé!'),
                ('text/plain; charset=utf-16', 'utf-16', 'Пример')]:
            response = BytesIO(expected.encode(encoding))
            response.headers = Message()
            response.headers['Content-Type'] = content_type
            with self.subTest(encoding=encoding), patch(
                    'urllib.request.urlopen', return_value=response):
                self.assertEqual(eznlp.get_text('data:,sample', is_url=True), expected)
                self.assertTrue(response.closed)

    def test_bad_encoding_closes_response_and_reports_failure(self):
        response = BytesIO(b'\xff')
        response.headers = Message()
        with patch('urllib.request.urlopen', return_value=response):
            with self.assertRaises(UnicodeDecodeError):
                eznlp.get_text('data:,sample', is_url=True)
        self.assertTrue(response.closed)
