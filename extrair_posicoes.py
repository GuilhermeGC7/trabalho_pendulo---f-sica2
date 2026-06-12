import cv2
import numpy as np
import pandas as pd

VIDEO = "video_pendulo.mp4"
CSV_SAIDA = "dados_pendulo.csv"

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    print("Erro ao abrir o vídeo!")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

print("FPS:", fps)

dados = []
frame_num = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_num == 0:
        print("Frame lido:", frame.shape)


    x_min = 500
    x_max = 1400

    y_min = 750
    y_max = 1080

    roi = frame[y_min:y_max, x_min:x_max]

    # ==========================================
    # HSV
    # ==========================================

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)


    lower_orange = np.array([5, 50, 50])
    upper_orange = np.array([35, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower_orange,
        upper_orange
    )

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    melhor_contorno = None
    melhor_area = 0

    for contorno in contours:

        area = cv2.contourArea(contorno)

        if area < 100:
            continue

        x, y, w, h = cv2.boundingRect(contorno)

        # mostra todos os objetos detectados
        cv2.rectangle(
            roi,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # mantém apenas objetos parecidos com círculos

        razao = w / h

        if razao < 0.6 or razao > 1.4:
            continue

        if area > melhor_area:
            melhor_area = area
            melhor_contorno = contorno


    if melhor_contorno is not None:

        M = cv2.moments(melhor_contorno)

        if M["m00"] != 0:

            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            cx += x_min
            cy += y_min

            tempo = frame_num / fps

            dados.append([
                frame_num,
                tempo,
                cx,
                cy
            ])

            cv2.circle(
                frame,
                (int(cx), int(cy)),
                8,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                frame,
                f"({int(cx)}, {int(cy)})",
                (int(cx) + 10, int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


    cv2.rectangle(
        frame,
        (x_min, y_min),
        (x_max, y_max),
        (255, 0, 0),
        2
    )

    cv2.imshow("Video", frame)
    cv2.imshow("Mascara", mask)

    tecla = cv2.waitKey(1)

    if tecla == 27:
        break

    frame_num += 1

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(
    dados,
    columns=[
        "frame",
        "tempo",
        "x",
        "y"
    ]
)

df.to_csv(
    CSV_SAIDA,
    index=False
)

print()
print(df.head())
print()
print("Total de pontos:", len(df))
print("Arquivo salvo:", CSV_SAIDA)