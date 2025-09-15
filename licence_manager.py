import os.path

from cryptography.fernet import Fernet
import subprocess
import hashlib
from shared import ENCRYPT_KEY, ENCRYPT_SEP, ENCRYPT_SALT, LICENCE_FILE_NAME


class Keys:
    MotherBoard = 1
    HardDisk = 2
    Processor = 4


def _generate_hash_key(license_key):
    sha3_hash = hashlib.sha3_256()
    sha3_hash.update(license_key.encode())
    return sha3_hash.hexdigest()


def machine_unique_licence(considered_ids=(Keys.MotherBoard | Keys.HardDisk | Keys.Processor)):
    machine_id = ""
    if (considered_ids & Keys.MotherBoard) != 0x00:
        chip_id = subprocess.check_output("wmic csproduct get uuid").decode()
        chip_id = chip_id.split("\r\r\n")[1].strip().upper()
        if chip_id.replace("-", "").replace("F", ""):
            machine_id += chip_id
    if (considered_ids & Keys.HardDisk) != 0x00:
        hdd_id = subprocess.check_output("wmic diskdrive get SerialNumber").decode()
        hdd_id = hdd_id.split("\r\r\n")[1].strip()
        machine_id += ENCRYPT_SEP+hdd_id
    if (considered_ids & Keys.Processor) != 0x00:
        cpu_id = subprocess.check_output("wmic cpu get ProcessorId").decode()
        machine_id += ENCRYPT_SEP+cpu_id.split("\n")[1].strip()

    licence_key = ""
    salt_id = 0
    for i in range(len(machine_id)):
        if not i % 5:
            licence_key += machine_id[salt_id:i]+str(ENCRYPT_SALT + (i*5))
            salt_id = i

    licence_key = _generate_hash_key(licence_key).upper()
    return "-".join([licence_key[i:i+6] for i in range(0, len(licence_key), 6)])


def _get_machine_id(KEYNAME):
    machine_id = None
    try:
        if KEYNAME == Keys.MotherBoard:
            chip_id = subprocess.check_output("wmic csproduct get uuid").decode()
            chip_id = chip_id.split("\r\r\n")[1].strip().upper()
            if chip_id.replace("-", "").replace("F", ""):
                machine_id = chip_id

        elif KEYNAME == Keys.HardDisk:
            hdd_id = subprocess.check_output("wmic diskdrive get SerialNumber").decode()
            hdd_id = hdd_id.split("\r\r\n")[1].strip()
            machine_id = hdd_id

        elif KEYNAME == Keys.Processor:
            cpu_id = subprocess.check_output("wmic cpu get ProcessorId").decode()
            machine_id = cpu_id.split("\n")[1].strip()

    except:
        pass

    return machine_id


def get_local_licence():
    try:
        with open(os.path.join("./", LICENCE_FILE_NAME), "rb") as file:
            _licence = file.read()
            crypto = Fernet(ENCRYPT_KEY)
            _licence = crypto.decrypt(_licence).decode()
            return _licence
    except:
        return None


def authenticate():
    local_key = get_local_licence()
    if local_key is not None:
        return machine_unique_licence() == local_key
    else:
        return False
