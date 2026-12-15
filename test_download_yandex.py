import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

from download_yandex import download, download_dataset, main


class DownloadTest(unittest.TestCase):
    @patch("download_yandex.download_dataset")
    def test_cli_loads_url_from_dotenv_and_accepts_explicit_override(self, fetch):
        url = "https://example.com/dataset?key=value"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(f"YANDEX_DISK_URL={url}\n", encoding="utf-8")
            with patch("download_yandex.__file__", str(root / "download_yandex.py")):
                with patch("sys.argv", ["download_yandex.py", ".", "--dataset"]):
                    main()
                fetch.assert_called_once_with(url, Path("."))
                with patch("sys.argv", ["download_yandex.py", "override", ".", "--dataset"]):
                    main()
                fetch.assert_called_with("override", Path("."))

    @patch("download_yandex.urlopen")
    def test_saves_only_complete_file_without_overwriting(self, urlopen):
        url = "https://disk.yandex.ru/d/example"
        path = "/Данные/a + b.zip"
        href = "https://example.com/archive"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "archive.zip"
            for size in ("4", "3"):
                metadata = io.BytesIO(b'{"href":"https://example.com/archive"}')
                file = io.BytesIO(b"zip")
                file.headers = {"Content-Length": size}
                urlopen.side_effect = [metadata, file]
                if size == "4":
                    with self.assertRaises(OSError):
                        download(url, output, path)
                    self.assertEqual(list(output.parent.iterdir()), [])
                else:
                    download(url, output, path)

            api_call, file_call = urlopen.call_args_list[-2:]
            self.assertEqual(parse_qs(urlsplit(api_call.args[0]).query), {"public_key": [url], "path": [path]})
            self.assertEqual(file_call.args[0], href)
            with self.assertRaises(FileExistsError):
                download(url, output, path)
            self.assertEqual(output.read_bytes(), b"zip")

    @patch("download_yandex.urlopen")
    def test_download_progress(self, urlopen):
        content = b"x" * (512 * 1024)
        with tempfile.TemporaryDirectory() as directory:
            for index, (length, is_tty, expected) in enumerate([
                (str(len(content)), True, ["50%", "100%"]),
                (None, True, ["524,288 байт"]),
                (str(len(content)), False, []),
            ]):
                output = Path(directory) / str(index)
                response = io.BytesIO(content)
                response.headers = {"Content-Length": length}
                urlopen.side_effect = [io.BytesIO(b'{"href":"https://example.com/file"}'), response]
                stderr = io.StringIO()
                with patch("sys.stderr", stderr), patch.object(stderr, "isatty", return_value=is_tty):
                    download("shared", output)
                progress = stderr.getvalue()
                if expected:
                    for text in expected:
                        self.assertIn(text, progress)
                    self.assertTrue(progress.endswith("\n"))
                else:
                    self.assertEqual(progress, "")

    @patch("download_yandex.urlopen")
    def test_dataset_publishes_only_after_safe_extraction(self, urlopen):
        def download_response(url, *, timeout):
            request = urlsplit(url)
            if request.netloc == "example.com":
                content = archive_bytes.getvalue() if request.path.endswith(".zip") else b"csv"
                response = io.BytesIO(content)
                response.headers = {"Content-Length": str(len(content))}
                return response
            params = parse_qs(request.query)
            path = params["path"][0]
            if request.path.endswith("/download"):
                data = {"href": f"https://example.com{path}"}
            else:
                names = ["dataset.zip", "sample.csv"] if path == "/C" else ["train.csv"]
                offset = int(params["offset"][0])
                items = [{"name": name, "type": "file"} for name in names[offset:offset + 1]]
                data = {"_embedded": {"items": items, "total": len(names)}}
            return io.BytesIO(json.dumps(data).encode())

        urlopen.side_effect = download_response
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("A", "B", "C"):
                (root / name).mkdir()
                (root / name / "main.ipynb").write_bytes(b"notebook")
            for member in ("../escaped.csv", "nested/data.csv"):
                archive_bytes = io.BytesIO()
                with ZipFile(archive_bytes, "w") as archive:
                    archive.writestr(member, b"data")
                if member.startswith(".."):
                    with self.assertRaises(ValueError):
                        download_dataset("shared", root)
                    self.assertEqual(sorted(path.name for path in root.iterdir()), ["A", "B", "C"])
                    for folder in root.iterdir():
                        self.assertEqual(list(folder.iterdir()), [folder / "main.ipynb"])
                else:
                    download_dataset("shared", root)

            for name in ("A/train.csv", "B/train.csv", "C/sample.csv"):
                self.assertEqual((root / name).read_bytes(), b"csv")
            self.assertEqual((root / "C/nested/data.csv").read_bytes(), b"data")
            self.assertFalse((root / "C/dataset.zip").exists())
            (root / "A/train.csv").write_bytes(b"local csv")
            (root / "C/nested/data.csv").write_bytes(b"local data")
            (root / "B/train.csv").unlink()
            urlopen.reset_mock()
            download_dataset("shared", root)

            requests = [urlsplit(call.args[0]) for call in urlopen.call_args_list]
            downloads = [parse_qs(req.query)["path"][0] for req in requests if req.path.endswith("/download")]
            self.assertEqual(downloads, ["/B/train.csv", "/C/dataset.zip"])
            self.assertEqual((root / "B/train.csv").read_bytes(), b"csv")
            self.assertEqual((root / "A/train.csv").read_bytes(), b"local csv")
            self.assertEqual((root / "C/nested/data.csv").read_bytes(), b"local data")
            for folder in root.iterdir():
                self.assertEqual((folder / "main.ipynb").read_bytes(), b"notebook")
