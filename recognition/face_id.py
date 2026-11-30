import os
from pathlib import Path

import face_recognition
import numpy as np

KNOWN_FACES_DIR = Path(
    os.environ.get(
        "KNOWN_FACES_DIR",
        str(Path(__file__).resolve().parents[1] / "known_faces"),
    )
)
TOLERANCE = 0.5


def load_known_faces():
    known_encodings = []
    known_names = []

    if not KNOWN_FACES_DIR.exists():
        KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
        return known_encodings, known_names

    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    for image_path in sorted(KNOWN_FACES_DIR.iterdir()):
        if image_path.suffix.lower() not in valid_exts:
            continue

        image = face_recognition.load_image_file(str(image_path))
        encodings = face_recognition.face_encodings(image)

        if not encodings:
            print(f"No face found in {image_path.name}")
            continue

        known_encodings.append(encodings[0])
        known_names.append(image_path.stem)

        print(f"Loaded face: {image_path.stem}")

    return known_encodings, known_names


def recognize_face(image, known_encodings, known_names):
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(
        image, face_locations
    )

    results = []

    for face_encoding in face_encodings:
        name = "Unknown"
        confidence = 0.0

        if known_encodings:
            distances = face_recognition.face_distance(
                known_encodings, face_encoding
            )

            best_idx = int(np.argmin(distances))

            if distances[best_idx] <= TOLERANCE:
                name = known_names[best_idx]
                confidence = float(1 - distances[best_idx])

        results.append({
            "name": name,
            "confidence": round(confidence, 2)
        })

    return results