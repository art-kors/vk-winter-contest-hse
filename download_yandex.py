"""Download a file or contest datasets via Yandex Disk's public REST API."""

import argparse
import json
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


API = "https://cloud-api.yandex.net/v1/disk/public/resources"
DATASET_FOLDERS = ("A", "B", "C")


def download(public_url: str, output: Path, path: str | None = None) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Файл уже существует: {output}")

    params = {"public_key": public_url}
    if path:
        params["path"] = path
    with urlopen(f"{API}/download?{urlencode(params)}", timeout=60) as response:
        href = json.load(response)["href"]
    if not isinstance(href, str) or not href.startswith("https://"):
        raise ValueError("Яндекс Диск не вернул HTTPS-ссылку на скачивание")

    with NamedTemporaryFile(dir=output.parent, delete_on_close=False) as temp:
        with urlopen(href, timeout=60) as response:
            copyfileobj(response, temp)
            size = response.headers.get("Content-Length")
            if size is not None and temp.tell() != int(size):
                raise OSError("Скачивание прервалось: получен не весь файл")
        temp.close()
        output.hardlink_to(temp.name)


def folder_files(public_url: str, folder: str):
    offset = 0
    while True:
        query = urlencode({
            "public_key": public_url, "path": f"/{folder}", "limit": 100, "offset": offset,
        })
        with urlopen(f"{API}?{query}", timeout=60) as response:
            page = json.load(response)["_embedded"]
        for item in page["items"]:
            # shortcut: contest folders are flat; recurse if the source layout changes.
            if item["type"] != "file":
                raise ValueError(f"В /{folder} ожидались только файлы: {item['name']!r}")
            yield item["name"]
        offset += len(page["items"])
        if offset >= page["total"]:
            return
        if not page["items"]:
            raise ValueError(f"Яндекс Диск вернул неполный список файлов в /{folder}")


def checked_parts(name: str) -> list[str]:
    parts = name.split("/")
    if any(part in ("", ".", "..") or any(c in part for c in "\\:\0") for part in parts):
        raise ValueError(f"Недопустимый путь: {name!r}")
    return parts


def unpack(archive: Path, folder: Path) -> None:
    with ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            name = member.filename.removesuffix("/") if member.is_dir() else member.filename
            target = folder.joinpath(*checked_parts(name))
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, target.open("xb") as output:
                    copyfileobj(source, output)


def download_dataset(public_url: str, root: Path) -> None:
    for folder in DATASET_FOLDERS:
        target = root / folder
        if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
            raise FileExistsError(f"Ожидалась пустая папка или новый путь: {target}")

    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary)
        for folder in DATASET_FOLDERS:
            target = stage / folder
            target.mkdir()
            for name in folder_files(public_url, folder):
                if len(checked_parts(name)) != 1:
                    raise ValueError(f"Недопустимое имя файла в /{folder}: {name!r}")
                path = f"/{folder}/{name}"
                print(f"Скачиваю {path}", flush=True)
                if folder == "C" and name.lower().endswith(".zip"):
                    archive = stage / "archive.zip"
                    download(public_url, archive, path)
                    print(f"Распаковываю {path}", flush=True)
                    unpack(archive, target)
                    archive.unlink()
                else:
                    download(public_url, target / name, path)
        for folder in DATASET_FOLDERS:
            (stage / folder).replace(root / folder)


def read_disk_url() -> str:
    env_file = Path(__file__).with_name(".env")
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    # shortcut: only a plain YANDEX_DISK_URL=value is needed; use dotenv if the config grows.
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip() == "YANDEX_DISK_URL" and value.strip():
            return value.strip()
    raise ValueError("Укажите YANDEX_DISK_URL в .env рядом со скриптом")


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать данные по публичной ссылке Яндекс Диска.")
    parser.add_argument("url", nargs="?", help="Публичная ссылка (по умолчанию YANDEX_DISK_URL из .env)")
    parser.add_argument("output", type=Path, help="Имя файла или существующий каталог для A, B и C")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--path", help="Путь к файлу внутри публичной папки, например /data/file.zip")
    mode.add_argument("--dataset", action="store_true", help="Скачать A, B и C и распаковать ZIP в C")
    args = parser.parse_args()
    try:
        url = args.url or read_disk_url()
        if args.dataset:
            download_dataset(url, args.output)
        else:
            download(url, args.output, args.path)
    except (OSError, HTTPException, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"Не удалось скачать данные: {error}\n")
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()
