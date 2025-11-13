import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

def dedos_arriba(hand_landmarks):
    dedos = []

    tips = [4, 8, 12, 16, 20]

    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0] - 1].x:
        dedos.append(1)
    else:
        dedos.append(0)

    for id in range(1, 5):
        if hand_landmarks.landmark[tips[id]].y < hand_landmarks.landmark[tips[id] - 2].y:
            dedos.append(1)
        else:
            dedos.append(0)
    return dedos

cap = cv2.VideoCapture(0)

print("Presiona 'ESC' para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    gesto = "Ninguno"

    if res.multi_hand_landmarks:
        for hand_landmarks in res.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            dedos = dedos_arriba(hand_landmarks)

            if dedos == [0,1,0,0,0]:  # Solo el índice arriba
                gesto = "izquierda"
            elif dedos == [0,1,1,0,0]:  # Índice y medio arriba
                gesto = "derecha"
            elif dedos == [1,0,0,0,0]:  # Solo pulgar arriba
                gesto = "adelante"
            elif dedos == [0,0,0,0,0]:  # Todos abajo
                gesto = "atras"

            cv2.putText(frame, f"Gesto: {gesto}", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)
            print("Detectado:", gesto)

    cv2.imshow("Reconocimiento de gestos", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

