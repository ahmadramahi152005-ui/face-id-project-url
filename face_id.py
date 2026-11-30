from pathlib import Path
import cv2
import face_recognition
import numpy as np


KNOWN_FACES_DIR = Path("known_faces")
TOLERANCE = 0.5  # Lower = stricter matching (0.45-0.55 is a good starting range)
FRAME_SCALE = 0.25  # Resize camera frames for smoother real-time FPS


def load_known_faces(folder: Path):
    known_encodings = []
    known_names = []

    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        return known_encodings, known_names

    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in valid_exts:
            continue

        image = face_recognition.load_image_file(str(image_path))
        encodings = face_recognition.face_encodings(image)
        if not encodings:
            print(f"Warning: No face found in {image_path.name}, skipping.")
            continue

        known_encodings.append(encodings[0])
        known_names.append(image_path.stem)
        print(f"Loaded face for: {image_path.stem}")

    return known_encodings, known_names


def main():
    known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)
    if not known_encodings:
        print(f"Add clear face images to '{KNOWN_FACES_DIR.resolve()}' and run again.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam (camera index 0).")
        return

    print("Press 'q' in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from webcam.")
            break

        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        inv_scale = int(1 / FRAME_SCALE)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            name = "Unknown"

            distances = face_recognition.face_distance(known_encodings, face_encoding)
            if len(distances) > 0:
                best_idx = int(np.argmin(distances))
                if distances[best_idx] <= TOLERANCE:
                    name = f"{known_names[best_idx]} ({1 - distances[best_idx]:.2f})"

            top *= inv_scale
            right *= inv_scale
            bottom *= inv_scale
            left *= inv_scale

            color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)
            cv2.putText(
                frame,
                name,
                (left + 6, bottom - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

        cv2.imshow("Face ID", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()