import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.Module1 import WebcamCapture
from modules.Module2 import HandDetector
from modules.Module3 import GestureRecognizer
from modules.Module4 import CommandExecutor

import cv2


def main():
    cam = WebcamCapture()
    detector = HandDetector()
    recognizer = GestureRecognizer()
    executor = CommandExecutor()

    if not cam.start():
        return

    while True:
        success, frame = cam.read_raw()
        if not success:
            break

        bgr, rgb, _ = cam.preprocess(frame)

        hands = detector.process_frame(rgb)

        if hands:
            hand = hands[0]

            gesture, conf = recognizer.recognize(hand)

            executor.execute(
                gesture,
                hand_data=hand,
                frame_w=cam.width,
                frame_h=cam.height
            )

            bgr = detector.draw_hand_data(bgr, hand)

            cv2.putText(bgr, f"{gesture}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 255), 2)

        else:
            recognizer.recognize(None)

        cv2.imshow("Gesture Control", bgr)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cam.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()