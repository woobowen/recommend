"""Small path/credential/copy-plan fixtures; no research asset is copied."""
from pathlib import Path
import tempfile
import unittest

from prepare_review import check_file, inventory_tree, safe_relative


class Packaging(unittest.TestCase):
    def test_paths(self):
        for name in ('/root/file', '../file', 'a/../../file', 'a\\b', '.git/config', '.env',
                     'a/__pycache__/module.pyc', 'a/.venv/activate', 'id_ed25519'):
            self.assertFalse(safe_relative(name), name)
        self.assertTrue(safe_relative('source/lc_rec/beauty_llama_ed/model.py'))

    def test_binary_credential_crossing_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.pt'
            # A recognizable private-key header crossing the scan boundary.
            path.write_bytes(b'x'*(1024**2-10)+b'-----BEGIN RSA ' + b'PRIVATE KEY-----')
            with self.assertRaisesRegex(ValueError, 'possible credential'):
                check_file(path, path.name)

    def test_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'target'
            target.write_text('test')
            link = root/'link'
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, 'unsafe input'):
                check_file(link, 'link')

    def test_logical_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'file.txt').write_text('test')
            plan, origins = {}, {}
            inventory_tree(root, 'prefix', plan, origins)
            self.assertEqual(list(plan), ['prefix/file.txt'])
            with self.assertRaisesRegex(ValueError, 'duplicate logical destination'):
                inventory_tree(root, 'prefix', plan, origins)

    def test_cache_excluded_and_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'review.py').write_text('test')
            (root/'__pycache__').mkdir()
            cache = root/'__pycache__/review.cpython-314.pyc'
            cache.write_bytes(b'compiled fixture')
            adjacent = root/'another.pyc'
            adjacent.write_bytes(b'compiled fixture')
            plan, origins, exclusions = {}, {}, []
            inventory_tree(root, 'prefix', plan, origins, exclusions)
            self.assertEqual(list(plan), ['prefix/review.py'])
            self.assertEqual(len(exclusions), 3)
            self.assertTrue(cache.exists() and adjacent.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
