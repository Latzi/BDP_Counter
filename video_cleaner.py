import os.path
import re
import datetime
import shutil
import traceback

IMAGE_NAME_PATTERN = r"\d*\s*Baguettes_(\d{4}_\d{2}_\d{2})\s(\d{2}\d{2}\d{2}_\d{6})"


def extract_date(folder_name):
    image_name_model = re.compile(IMAGE_NAME_PATTERN)
    res = image_name_model.search(folder_name)
    if res is not None:
        _date, _time = res.groups()
        _datetime = datetime.datetime.strptime(f"{_date} {_time}", "%Y_%m_%d %H%M%S_%f")
        return _datetime
    else:
        return None


def is_old(date, threshold):
    if isinstance(date, datetime.datetime):
        if date + datetime.timedelta(days=threshold) >= datetime.datetime.now():
            return False
        else:
            return True
    else:
        return None


def delete_old_files(folder, threshold):
    try:
        old_images = [os.path.join(folder, image)
                       for image in os.listdir(folder)
                       if (os.path.isfile(os.path.join(folder, image)) and image.endswith(".jpg")
                           and is_old(extract_date(image), threshold))]

        for folder in old_images:
            os.remove(folder)
            print("removing :", folder)

        return True
    except:
        print(traceback.format_exc())
        return False
