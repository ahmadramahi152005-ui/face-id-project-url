import cv2
import requests
import time

SERVER_URL = "http://localhost:5000/recognize"
CAMERA_INDEX = 0
PROCESS_INTERVAL = 0.5

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Camera started. Press 'q' to quit.")

    last_process_time = 0
    detected_faces = []
    server_error = None

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read webcam frame.")
            break

        current_time = time.time()

        # Send a frame to the recognition server every 0.5 seconds
        if current_time - last_process_time >= PROCESS_INTERVAL:
            last_process_time = current_time

            success, encoded_image = cv2.imencode(".jpg", frame)

            if success:
                try:
                    response = requests.post(
                        SERVER_URL,
                        files={
                            "image": (
                                "frame.jpg",
                                encoded_image.tobytes(),
                                "image/jpeg"
                            )
                        },
                        timeout=10
                    )

                    response.raise_for_status()
                    detected_faces = response.json().get("faces", [])
                    server_error = None

                except requests.RequestException as error:
                    detected_faces = []
                    server_error = str(error)

        # Display recognition results
        y_position = 35

        for face in detected_faces:
            name = face["name"]
            confidence = face["confidence"]

            label = name

            if name != "Unknown":
                label += f" ({confidence:.2f})"

            cv2.putText(
                frame,
                label,
                (20, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0) if name != "Unknown" else (0, 0, 255),
                2
            )

            y_position += 35

        if server_error:
            cv2.putText(
                frame,
                "Recognition server unavailable",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        cv2.imshow("Face ID - Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()