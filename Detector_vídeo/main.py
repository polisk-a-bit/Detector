import cv2
import cvzone

videoPath = "example1.mp4"
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
modeloPath = "frozen_inference_graph.pb"
classesPath = "coco.names"

with open(classesPath, "r") as f:  # Lê as classes dos obejtos
    classesList = f.read().splitlines()

net = cv2.dnn_DetectionModel(modeloPath, configPath)  # Cria a rede de detecção

net.setInputSize(320, 320)  # Tamanho da imagem de entrada
net.setInputScale(1.0 / 127.5)  # Tamanho da escala
net.setInputMean((127.5, 127.5, 127.5))  # Canais da imagem RGB
net.setInputSwapRB(True)  # Converte BGR para RGB

video = cv2.VideoCapture(videoPath)  # Recebe o vídeo

while True:
    check, img = (
        video.read()
    )  # Abre o vídeo. IMG recebe a imagem do vídeo. CHECK verifica o IMG ainda está recebendo imagem
    img = cv2.resize(img, (1270, 720))  # Redimensiona o vídeo

    labels, confs, bboxs = net.detect(
        img, confThreshold=0.5
    )  # Envia a imagem para a rede e retorna os valores de confiança e a posição dos obejtos

    confs = list(
        map(float, confs)
    )  # Recebe os valores de confiança e os converte para floats

    for id, bbox in enumerate(bboxs):  # Extrai as coordenadas dos obejetos e das caixas
        x, y, w, h = bbox  # Coordenadas x e y, altura e largura
        cv2.rectangle(
            img, (x, y), (x + w, y + h), (0, 255, 0), 2
        )  # Cria um retnângulo em volta do objeto. (x,y) = posição inicial. (x+w,y+h) = posição final. (0, 255, 0) = cor do retângulo. 2 = expessura do retângulo

        cvzone.putTextRect(
            img, f"{classesList[labels[id]-1]}, {round(confs[id],2)}", (x, y - 10), 1, 2
        )  # Adiciona textos com o nome do obejeto e a confiança, e determnina suas posições

    cv2.imshow("IMG", img)  # Mostra o conteúdo do vídeo
    cv2.waitKey(1)  # Deixa o vídeo aberto
