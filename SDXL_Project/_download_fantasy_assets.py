from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

project = Path(__file__).parent
images = project / "fantasy_images"
videos = project / "fantasy_videos"
images.mkdir(exist_ok=True)
subprocess.run(["taskkill", "/F", "/IM", "ffmpeg.exe"], capture_output=True)
removed = 0
for path in videos.rglob("*.mp4"):
    if path.is_file():
        path.unlink()
        removed += 1
def download(number):
    target = images / f"{number}.jpg"
    for _ in range(4):
        try:
            request = Request(
                f"https://loremflickr.com/1024/768/fantasy,enchanted,forest?lock={number}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urlopen(request, timeout=60) as response:
                data = response.read()
            if len(data) > 10000 and data[:2] == b"\xff\xd8":
                target.write_bytes(data)
                return number, True
        except Exception:
            pass
    target.unlink(missing_ok=True)
    return number, False

with ThreadPoolExecutor(max_workers=12) as executor:
    results = list(executor.map(download, range(1, 101)))
failed = [number for number, ok in results if not ok]
print(f"removed_mp4={removed}")
print(f"failed_numbers={failed}")
