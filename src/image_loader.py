from pathlib import Path
from PIL import Image

def load_images(folder_path):

    images= []

    image_files = list(Path(folder_path).glob("*"))

    for image_file in image_files:

        if image_file.suffix.lower()in [".jpg", ".jpeg", ".png", ".bmp", ".gif"]:
            
            img = Image.open(image_file)

            images.append({
            "path":str(image_file),
            "image": img,
            "filename":image_file.name})

    return images

def load_single_image(image_path):

    image_path=Path(image_path)

    with Image.open(image_path) as img:
        image =img.convert("RGB").copy()
    return {
         "path": str(image_path),
        "image": image,
        "filename": image_path.name
    }



