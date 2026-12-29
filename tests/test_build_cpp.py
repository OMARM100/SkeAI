import unittest

from tools.build_cpp import _library_link_argument


class PythonLibraryLinkArgumentTests(unittest.TestCase):
    def test_mingw_import_library_strips_compound_suffix(self) -> None:
        self.assertEqual(
            _library_link_argument("libpython3.14.dll.a"),
            "python3.14",
        )

    def test_linux_shared_library(self) -> None:
        self.assertEqual(
            _library_link_argument("libpython3.11.so"),
            "python3.11",
        )

    def test_static_library(self) -> None:
        self.assertEqual(
            _library_link_argument("libpython3.11.a"),
            "python3.11",
        )

    def test_darwin_library(self) -> None:
        self.assertEqual(
            _library_link_argument("libpython3.12.dylib"),
            "python3.12",
        )

    def test_unknown_library_format_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Unsupported Python library"):
            _library_link_argument("python314.lib")


if __name__ == "__main__":
    unittest.main()
