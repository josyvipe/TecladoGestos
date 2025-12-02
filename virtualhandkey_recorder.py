import cv2
import mediapipe as mp
import time
import numpy as np
import os # Importamos os para posibles manipulaciones de archivos

# Configuración de MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
# Utilizamos la configuración de manos para la detección
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1)

# --- Configuración para el Flujo 2 (Reconocimiento de Secuencias) ---
# Número de frames que definen una seña (ej: 3 segundos a 10 fps)
MAX_SEQUENCE_LENGTH = 30 
# Listas para almacenar las secuencias de movimientos recolectadas
recorded_sequences_data = [] # ALMACENA: las secuencias de coordenadas (X_data)
recorded_sequences_labels = [] # ALMACENA: las etiquetas de las señas (y_labels)
# Estado actual del grabador
is_recording = False
current_sequence = []
sequence_label = "HOLA" # Etiqueta actual. CÁMBIALA MANUALMENTE (o usa un input) ANTES DE GRABAR OTRA SEÑA.

# --- Variables del Flujo 1 (Teclado Dactilológico Original) ---
# Diccionario de gestos (manteniendo el mapeo original)
gestures = {
    (0, 0): " ", (1, 0): "A", (2, 0): "B", (3, 0): "C", (4, 0): "D", 
    (0, 1): "E", (0, 2): "F", (0, 3): "G", (0, 4): "H", (1, 1): "I", 
    (1, 2): "J", (1, 3): "K", (1, 4): "L", (2, 1): "M", (2, 2): "N", 
    (2, 3): "O", (2, 4): "P", (3, 1): "Q", (3, 2): "R", (3, 3): "S", 
    (3, 4): "T", (4, 1): "U", (4, 2): "V", (4, 3): "W", (4, 4): "X", 
    (5, 5): "Y", (5, 0): "Z", 
}

detected_text = ""
detected_in_real_time = ""
last_detection_time = time.time()
COOLDOWN_TIME = 3.0 # Intervalo de 3 segundos para el teclado dactilológico

# Función para contar los dedos levantados (simplificada para compatibilidad)
def count_fingers(landmarks):
    # Puntos de referencia de la punta de los dedos
    tip_ids = [4, 8, 12, 16, 20]
    fingers_up = 0

    # Lógica de detección del pulgar (diferente)
    if landmarks[tip_ids[0]].x < landmarks[tip_ids[0] - 1].x: # Pulgar a la izquierda del punto 3 (aproximado)
         fingers_up += 1

    # Lógica de detección de los otros 4 dedos
    for id in tip_ids[1:]:
        # Si la punta del dedo (id) está por encima del nudillo inferior (id - 2)
        if landmarks[id].y < landmarks[id - 2].y:
            fingers_up += 1
    return fingers_up

# --- NUEVA FUNCIÓN: EXPORTAR DATOS PARA ENTRENAMIENTO LSTM ---
def export_data(data_list, label_list, current_label):
    # Convertir la lista de secuencias a un único array NumPy
    # Esto prepara los datos para el entrenamiento en TensorFlow/Keras
    try:
        X = np.array(data_list)
        Y = np.array(label_list)
    except Exception as e:
        print(f"[ERROR DE EXPORTACIÓN] Error al convertir a NumPy array: {e}")
        return

    # Crear nombres de archivo únicos con la etiqueta actual y la fecha
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # El nombre del archivo incluye la etiqueta que se estaba grabando
    data_filename = f"X_data_{current_label}_{timestamp}.npy"
    label_filename = f"y_labels_{current_label}_{timestamp}.npy"
    
    # Guardar los datos de las secuencias (X)
    np.save(data_filename, X)
    
    # Guardar las etiquetas (Y)
    np.save(label_filename, Y)
    
    print(f"\n[EXPORTACIÓN EXITOSA]")
    print(f"Total de secuencias guardadas: {len(data_list)}")
    print(f"Datos de Secuencias (X) guardados en: {data_filename}")
    print(f"Etiquetas (Y) guardadas en: {label_filename}")
    
    # Limpiar las listas después de guardar
    data_list.clear()
    label_list.clear()
    print("Datos temporales limpiados de la memoria.")


# Captura de video
cap = cv2.VideoCapture(0)

print(f"--- Sistema VirtualHandKey Iniciado ---")
print(f"Etiqueta actual para grabación: '{sequence_label}'")
print(f"Presiona 'r' para INICIAR/DETENER la grabación de la secuencia (Flujo 2).")
print(f"Presiona 's' para EXPORTAR TODOS los datos grabados (X y Y) a archivos .npy.")
print(f"Presiona 'ESC' para salir.")


while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1) # Voltear la imagen horizontalmente (efecto espejo)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_image)

    left_hand_fingers_up = None
    right_hand_fingers_up = None
    
    # Lista temporal para guardar las coordenadas de la mano principal para la grabación
    current_frame_data = [] 

    if results.multi_hand_landmarks:
        # Lógica para extraer datos para la grabación (Flujo 2) y dibujar
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            
            # 1. IDENTIFICACIÓN Y DIBUJO DE MANOS
            label = handedness.classification[0].label
            
            # Dibujar los landmarks de la mano
            mp_drawing.draw_landmarks(
                image, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0) if label == 'Right' else (255, 0, 0), thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=(0, 140, 0) if label == 'Right' else (140, 0, 0), thickness=2)
            )

            # 2. EXTRACCIÓN DE DATOS PARA GRABACIÓN (Flujo 2)
            # Solo guardaremos los landmarks de la mano principal (derecha) para la secuencia.
            if is_recording and label == 'Right':
                for landmark in hand_landmarks.landmark:
                    # Extraer coordenadas X, Y, Z de los 21 puntos (63 valores por frame)
                    current_frame_data.extend([landmark.x, landmark.y, landmark.z])
                
                # Si se detectó la mano, rompemos el loop para no duplicar la lógica de grabación
                break 

            # 3. LÓGICA DE DETECCIÓN DE GESTOS (Flujo 1)
            landmarks = hand_landmarks.landmark
            fingers_up = count_fingers(landmarks)

            # Asignar la cantidad de dedos levantados a la mano izquierda o derecha
            if label == 'Left':
                left_hand_fingers_up = fingers_up
            else:
                right_hand_fingers_up = fingers_up
        
        # Agregar el frame a la secuencia si la grabación está activa y se extrajo data
        if is_recording and current_frame_data:
            current_sequence.append(np.array(current_frame_data, dtype=np.float32))

        # Lógica del Flujo 1: Detección Dactilológica (si ambas manos están presentes)
        if left_hand_fingers_up is not None and right_hand_fingers_up is not None:
            gesture = (left_hand_fingers_up, right_hand_fingers_up)
            if gesture in gestures:
                current_time = time.time()
                if current_time - last_detection_time >= COOLDOWN_TIME:
                    detected_char = gestures[gesture]
                    detected_text += detected_char
                    last_detection_time = current_time

                detected_in_real_time = gestures[gesture]
            else:
                detected_in_real_time = f"Gesto: {left_hand_fingers_up}, {right_hand_fingers_up} (No Mapeado)"
        else:
            detected_in_real_time = "Esperando ambas manos..."
    else:
        detected_in_real_time = "Esperando manos..."
    
    # 4. MANEJO DEL ESTADO DE GRABACIÓN (Flujo 2)
    if is_recording:
        # Mostrar el estado de la grabación
        progress = len(current_sequence)
        cv2.putText(image, f"GRABANDO: {sequence_label} ({progress}/{MAX_SEQUENCE_LENGTH} Frames)", 
                    (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Detener si se alcanza la longitud máxima
        if progress >= MAX_SEQUENCE_LENGTH:
            is_recording = False
            print(f"\n--- Secuencia '{sequence_label}' CAPTURADA ({progress} frames) ---")
            recorded_sequences_data.append(np.array(current_sequence)) # Guardamos como array NumPy
            recorded_sequences_labels.append(sequence_label) # Guardamos la etiqueta
            current_sequence = []
            
    # 5. VISUALIZACIÓN EN PANTALLA
    # Cuadros de texto para el Flujo 1
    cv2.rectangle(image, (10, 10), (600, 60), (255, 255, 255), -1)
    cv2.putText(image, f"Dactilologico (3s): {detected_text[-30:]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    
    cv2.rectangle(image, (10, 70), (600, 120), (255, 255, 255), -1)
    cv2.putText(image, f"Gesto en Vivo: {detected_in_real_time}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

    cv2.imshow("Teclado Virtual / Recolector de Secuencias", image)

    # Manejo de teclas
    key = cv2.waitKey(1) & 0xFF
    
    # Salir con ESC
    if key == 27:
        break
    
    # Tecla 'r' para Iniciar/Detener la grabación (Flujo 2)
    if key == ord('r'):
        if not is_recording:
            if len(recorded_sequences_data) == 0:
                print(f"\n*** IMPORTANTE: Cambia la variable 'sequence_label' en el código para grabar otra seña. ***")

            current_sequence = []
            is_recording = True
            print(f"--- Grabación INICIADA para la seña: {sequence_label} ---")
            print("Mueve la mano para realizar la seña.")
        else:
            is_recording = False
            if len(current_sequence) > 5:
                print(f"\n--- Secuencia '{sequence_label}' GUARDADA manualmente ({len(current_sequence)} frames) ---")
                recorded_sequences_data.append(np.array(current_sequence))
                recorded_sequences_labels.append(sequence_label)
                current_sequence = []
            else:
                 print(f"--- Grabación detenida. Pocos frames ({len(current_sequence)}). Descartada. ---")
                 current_sequence = []

    # Tecla 's' para Guardar y Exportar Datos (Flujo 2)
    if key == ord('s'):
        if recorded_sequences_data:
            export_data(recorded_sequences_data, recorded_sequences_labels, sequence_label)
        else:
            print("[ALERTA] No hay datos grabados para exportar.")


# Limpieza al cerrar la cámara
cap.release()
cv2.destroyAllWindows()

# 6. RESUMEN DE DATOS RECOLECTADOS (para el Flujo 2)
if recorded_sequences_data:
    print("\n=======================================================")
    print(f"RESUMEN DE SECUENCIAS LISTAS PARA ENTRENAMIENTO LSTM:")
    print("=======================================================")
    for idx, seq in enumerate(recorded_sequences_data):
        print(f"[{idx+1}] Etiqueta: '{recorded_sequences_labels[idx]}' | Longitud: {seq.shape[0]} frames | Dimensión de datos: (Frames, 63 Coordenadas)")
    print("\nPresiona 's' antes de cerrar el programa para guardar los archivos .npy.")