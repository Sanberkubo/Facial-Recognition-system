import cv2
import face_recognition
import numpy as np
from datetime import datetime


class FaceAttendanceSystem:
    def _init_(self, encoding_file='ImageEncoding.npy', names_file='ImageNames.txt',
                 attendance_file='Attendance.csv', resize_factor=0.25):

        self.encoding_file = encoding_file
        self.names_file = names_file
        self.attendance_file = attendance_file
        self.resize_factor = resize_factor

        # Load known face encodings and labels
        self.known_face_encodings = self.load_encodings()
        self.known_face_names = self.load_names()

    def load_encodings(self):
        """Load stored face encodings from .npy file."""
        try:
            return np.load(self.encoding_file)
        except FileNotFoundError:
            print(f"Error: Encoding file '{self.encoding_file}' not found.")
            return []

    def load_names(self):
        """Load known face names from text file."""
        names = []
        try:
            with open(self.names_file, "r") as file:
                for name in file:
                    names.append(name.strip())
        except FileNotFoundError:
            print(f"Error: Names file '{self.names_file}' not found.")
        return names

    def mark_attendance(self, name):
        """Mark attendance only once per person."""
        try:
            with open(self.attendance_file, 'r+') as f:
                data = f.readlines()
                name_list = [line.split(',')[0] for line in data]

                if name not in name_list:
                    now = datetime.now()
                    f.write(f"\n{name},{now.strftime('%H:%M:%S')}")
        except FileNotFoundError:
            # If file doesn't exist, create it and write entry
            with open(self.attendance_file, 'w') as f:
                now = datetime.now()
                f.write(f"{name},{now.strftime('%H:%M:%S')}")

    def detect_known_faces(self, frame):
        """Detect faces and match with known face encodings."""
        small_frame = cv2.resize(frame, (0, 0), fx=self.resize_factor, fy=self.resize_factor)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect face locations and encodings
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []

        for encoding in face_encodings:
            matches = face_recognition.compare_faces(self.known_face_encodings, encoding)
            face_distances = face_recognition.face_distance(self.known_face_encodings, encoding)

            best_match_index = np.argmin(face_distances)
            name = "Unknown"

            if matches[best_match_index]:
                name = self.known_face_names[best_match_index]

            self.mark_attendance(name)
            face_names.append(name)

        # Scale face locations back to original frame size
        face_locations = np.array(face_locations) / self.resize_factor
        return face_locations.astype(int), face_names

    def start_camera(self):
        """Start webcam and perform real-time face detection + attendance."""
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture video frame.")
                break

            face_locations, face_names = self.detect_known_faces(frame)

            # Draw boxes and names
            for (top, right, bottom, left), name in zip(face_locations, face_names):
                cv2.rectangle(frame, (left, top), (right, bottom), (200, 0, 0), 4)
                cv2.putText(frame, name, (left, top - 10),
                            cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 200), 2)

            cv2.imshow("Face Recognition Attendance", frame)

            key = cv2.waitKey(1)
            if key == 27:  # ESC key
                break

        cap.release()
        cv2.destroyAllWindows()


# -----------------------------
# Run the system
# -----------------------------

if _name_ == "_main_":
    system = FaceAttendanceSystem()
    system.start_camera()