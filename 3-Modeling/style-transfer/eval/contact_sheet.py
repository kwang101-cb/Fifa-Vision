"""Fixed-frame comparison grids."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def contact_sheet(paths: list[str], destination: Path, columns: int = 4) -> None:
    if not paths:
        return
    width, height = 240, 135
    sheet = Image.new("RGB", (columns * width, ((len(paths) + columns - 1) // columns) * (height + 24)))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            thumbnail = ImageOps.fit(image.convert("RGB"), (width, height))
        x, y = (index % columns) * width, (index // columns) * (height + 24)
        sheet.paste(thumbnail, (x, y))
        draw.text((x + 2, y + height + 2), Path(path).name, fill="white")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)
