"""Run the wrapper tests without downloading models or making web requests."""
from email.message import Message
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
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


class IndexTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.docs = self.root / 'notes'
        self.docs.mkdir()
        (self.docs / 'b.txt').write_text('café\n東京', encoding='utf-8')
        (self.docs / 'a.txt').write_text('Málaga', encoding='utf-8-sig')
        (self.docs / 'notes.bin').write_bytes(b'\xff')
        self.target = self.root / 'index'
        self.qa = Mock()
        self.qa.initialize_index.side_effect = self.initialize
        self.qa.index_from_list.side_effect = self.build
        self.count = 2
        factory = patch.object(eznlp.text, 'SimpleQA', self.qa)
        factory.start()
        self.addCleanup(factory.stop)

    def initialize(self, folder):
        folder = Path(folder)
        if folder.exists():
            raise ValueError('already exists')
        folder.mkdir(parents=True)
        return Mock(doc_count=lambda: self.count)

    def build(self, documents, folder, **kwargs):
        (Path(folder) / '_MAIN_1.toc').write_text('|'.join(documents), encoding='utf-8')

    def previous(self):
        self.target.mkdir()
        old = self.target / '_MAIN_1.toc'
        old.write_text('old')
        return old

    def test_documented_path_keeps_unicode_and_orders_text_files(self):
        (self.docs / 'folder.txt').mkdir()
        result = eznlp.search_make_index(str(self.docs), str(self.target))
        self.assertEqual((self.target / '_MAIN_1.toc').read_text(encoding='utf-8'),
                         'Málaga|café\n東京')
        self.qa.assert_called_once_with(str(self.target))
        self.assertIs(result, self.qa.return_value)

    def test_rebuild_does_not_replace_index_on_missing_or_invalid_input(self):
        old = self.previous()
        empty = self.root / 'empty'
        empty.mkdir()
        invalid = self.root / 'invalid'
        invalid.mkdir()
        (invalid / 'file.txt').write_bytes(b'\xff')
        for source in [self.root / 'missing', empty, invalid]:
            with self.subTest(source=source):
                with self.assertRaises((ValueError, OSError)):
                    eznlp.search_make_index(source, self.target, rebuild=True)
                self.assertEqual(old.read_text(), 'old')
        self.qa.initialize_index.assert_not_called()

    def test_rebuild_keeps_last_index_if_writing_or_opening_fails(self):
        old = self.previous()
        for fail in [self.qa.index_from_list, self.qa]:
            with self.subTest(stage=fail):
                fail.side_effect = RuntimeError('forced')
                with self.assertRaisesRegex(RuntimeError, 'forced'):
                    eznlp.search_make_index(self.docs, self.target, rebuild=True)
                self.assertEqual(old.read_text(), 'old')
                self.assertEqual(set(self.root.iterdir()), {self.docs, self.target})
                fail.side_effect = self.build if fail is self.qa.index_from_list else None

    def test_no_indexed_passages_keeps_last_index(self):
        old = self.previous()
        self.count = 0
        with self.assertRaises(ValueError):
            eznlp.search_make_index(self.docs, self.target, rebuild=True)
        self.assertEqual(old.read_text(), 'old')

    def test_rebuild_must_be_explicit_and_preserves_unrelated_files(self):
        old = self.previous()
        with self.assertRaises(ValueError):
            eznlp.search_make_index(self.docs, self.target)
        self.assertEqual(old.read_text(), 'old')
        other = self.target / 'unrelated.txt'
        other.write_text('keep')
        with self.assertRaises(ValueError):
            eznlp.search_make_index(self.docs, self.target, rebuild=True)
        self.assertEqual(other.read_text(), 'keep')

    def test_rebuild_rejects_source_as_destination(self):
        with self.assertRaises(ValueError):
            eznlp.search_make_index(self.docs, self.docs, rebuild=True)
        self.assertTrue((self.docs / 'a.txt').is_file())

    def test_successful_rebuild_reopens_the_final_path(self):
        old = self.previous()
        result = eznlp.search_make_index(self.docs, self.target, rebuild=True)
        self.assertEqual(old.read_text(encoding='utf-8'), 'Málaga|café\n東京')
        self.qa.assert_called_once_with(str(self.target))
        self.assertIs(result, self.qa.return_value)
        self.assertEqual(set(self.root.iterdir()), {self.docs, self.target})

    def test_changed_index_is_not_replaced(self):
        old = self.previous()

        def concurrent_writer(*args, **kwargs):
            self.build(*args, **kwargs)
            old.write_text('another rebuild')

        self.qa.index_from_list.side_effect = concurrent_writer
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            eznlp.search_make_index(self.docs, self.target, rebuild=True)
        self.assertEqual(old.read_text(), 'another rebuild')

    def test_unrelated_table_of_contents_is_not_an_index(self):
        self.target.mkdir()
        notes = self.target / '_MAIN_notes.toc'
        notes.write_text('chapter 1')
        with self.assertRaises(ValueError):
            eznlp.search_make_index(self.docs, self.target, rebuild=True)
        self.assertEqual(notes.read_text(), 'chapter 1')


class EntityTests(unittest.TestCase):
    def test_spawned_worker_returns_large_results_and_exceptions(self):
        script = Path(__file__).with_name('_entity_worker.py')
        for case in ['large', 'error']:
            with self.subTest(case=case):
                subprocess.run([sys.executable, '-I', '-B', str(script), case],
                               check=True, timeout=30)
