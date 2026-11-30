import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recognition.face_id import load_known_faces


class LoadKnownFacesTests(unittest.TestCase):
    def test_numbered_photos_use_existing_base_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            for filename in (
                "Yazan.jpeg",
                "Yazan1.jpeg",
                "Yazan2.jpeg",
                "Ahmed2024.jpeg",
            ):
                (folder / filename).touch()

            with (
                patch("recognition.face_id.KNOWN_FACES_DIR", folder),
                patch(
                    "recognition.face_id.face_recognition.load_image_file",
                    return_value=object(),
                ),
                patch(
                    "recognition.face_id.face_recognition.face_encodings",
                    return_value=[object()],
                ),
            ):
                _, names = load_known_faces()

        self.assertEqual(names, ["Ahmed2024", "Yazan", "Yazan", "Yazan"])


if __name__ == "__main__":
    unittest.main()
