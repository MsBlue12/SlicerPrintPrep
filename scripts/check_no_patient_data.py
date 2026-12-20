#!/usr/bin/env python3
"""Refuse commits that contain medical image data.

Checks every given file (or every tracked file with --all) for:
  * medical-image / 3D-model file extensions,
  * the DICOM signature ("DICM" at byte 128), whatever the file is called,
  * DICOM patient-identity tags in binary files.
Exit code 1 lists the offending files.
"""
import os, subprocess, sys

BLOCKED_EXT = ('.dcm', '.dicom', '.nii', '.nii.gz', '.nrrd', '.nhdr', '.mha', '.mhd', '.stl', '.3mf',
               '.obj', '.ply', '.mrb', '.mrml', '.vtk', '.vtp', '.vti', '.raw')
PATIENT_TAGS = (b'\x10\x00\x10\x00', b'\x10\x00\x30\x00')   # (0010,0010) name, (0010,0030) birth date
ALLOWED_DIRS = ('docs/images/',)                              # rendered PNG/JPG screenshots only


def bad(path):
    low = path.lower()
    if low.endswith(BLOCKED_EXT):
        return 'medical image / model file type'
    try:
        with open(path, 'rb') as f:
            head = f.read(132)
            if len(head) == 132 and head[128:132] == b'DICM':
                return 'DICOM file (signature found)'
            if not low.endswith(('.png', '.jpg', '.jpeg', '.svg', '.md', '.py', '.txt', '.yml', '.yaml', '.cmake')) \
                    and not os.path.basename(low) in ('license', 'cmakelists.txt'):
                f.seek(0); data = f.read(2_000_000)
                if b'\x00' in data and any(t in data for t in PATIENT_TAGS):
                    return 'binary file containing DICOM patient tags'
    except (IsADirectoryError, FileNotFoundError):
        pass
    return None


def main(argv):
    files = argv
    if not files or files == ['--all']:
        files = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, check=True).stdout.split()
    problems = [(f, r) for f in files if (r := bad(f))]
    if problems:
        print('Refusing to commit files that look like patient data:')
        for f, r in problems:
            print(f'  {f}: {r}')
        print('Keep scans and models made from them out of this repository.')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
