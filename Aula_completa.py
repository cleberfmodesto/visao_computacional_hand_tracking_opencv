"""
Aula Completa - Visao Computacional: Hand Tracking com OpenCV e MediaPipe (Python 3.14)

Versao em script (.py) da Aula Completa, com as mesmas funcoes do notebook
Aula_completa.ipynb: teclado virtual (mao esquerda), atalhos de aplicativos
(mao direita) e quadro de desenho (2 maos).

Adaptacoes em relacao ao script original (Python 3.10):
- MediaPipe Tasks (HandLandmarker) no lugar de mp.solutions, que nao existe
  no mediapipe 1.3.0 (Python 3.14).
- Fonte de video pela variavel de ambiente VIDEO_SOURCE (padrao: IP Webcam
  em http://localhost:8555/video). Aceita URL, caminho .mp4 ou indice da webcam.
- Abertura de aplicativos por plataforma: no Windows, os caminhos originais
  com os.startfile; no Linux, gedit / google-chrome / gnome-calculator.
- Teclado virtual (pynput) com substituto quando nao ha servidor X (VPS sem
  tela): o texto continua sendo acumulado e salvo em texto.txt.
- Frames redimensionados para 1280x720, porque o IP Webcam entrega 1920x1080
  e o quadro de desenho falharia com tamanhos diferentes.
- Deteccao com lado_invertido=True, porque a imagem e espelhada antes de
  detectar e o MediaPipe inverte os rotulos de lado em imagem espelhada.
- Thread UltimoFrame: processa sempre o frame mais recente, sem fila de atraso.
- Sem tela, salva uma previa (preview.jpg) em vez de abrir as janelas.

Uso:
    python Aula_completa.py
    VIDEO_SOURCE=1 DURACAO_MAX_SEGUNDOS=30 python Aula_completa.py

Ao final, o texto digitado e salvo em texto.txt e o quadro em quadro.png.
Encerrar com ESC ou com o gesto indicador + mindinho da mao direita.
"""

import os
import platform
import subprocess
import threading
import time
from time import sleep

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

try:
    from pynput.keyboard import Controller as _ControllerReal
    teclado = _ControllerReal()
    print("Teclado real (pynput) ativo: as letras digitadas vao para o computador.")
except Exception as erro:
    print(f"Sem teclado real ({erro}). Usando teclado substituto: as letras so aparecem na tela.")
    class _TecladoSubstituto:
        def press(self, tecla):
            print(f"[teclado] {tecla}")
    teclado = _TecladoSubstituto()

# Cores no padrao BGR do OpenCV
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)
AZUL = (255, 0, 0)
VERDE = (0, 255, 0)
VERMELHO = (0, 0, 255)
AZUL_CLARO = (255, 255, 0)

resolucao_x = 1280
resolucao_y = 720

# Estado dos aplicativos (para abrir cada um uma so vez por gesto)
bloco_notas = False
chrome = False
calculadora = False

# Layout do teclado virtual: 3 fileiras de letras
teclas = [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
          ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
          ['Z', 'X', 'C', 'V', 'B', 'N', 'M', ',', '.', ' ']]
offset = 50
contador = 0
texto = '>'

# Quadro de desenho: comeca branco, do tamanho do video
img_quadro = np.ones((resolucao_y, resolucao_x, 3), np.uint8) * 255
cor_pincel = (255, 0, 0)
espessura_pincel = 7
x_quadro, y_quadro = 0, 0

# Conexoes entre os 21 pontos da mao (mesmas do MediaPipe Hands)
CONEXOES_MAO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def desenhar_maos(img, lista_maos):
    altura, largura = img.shape[:2]
    for marcacoes in lista_maos:
        pontos = [(int(p.x * largura), int(p.y * altura)) for p in marcacoes]
        for a, b in CONEXOES_MAO:
            cv2.line(img, pontos[a], pontos[b], (255, 255, 255), 2)
        for x, y in pontos:
            cv2.circle(img, (x, y), 4, (0, 0, 255), -1)


opcoes = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector_maos = vision.HandLandmarker.create_from_options(opcoes)
_ultimo_ts = [0]


def encontra_coordenadas_maos(img, lado_invertido=False):
    altura, largura = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    imagem_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    ts = int(time.monotonic() * 1000)
    if ts <= _ultimo_ts[0]:
        ts = _ultimo_ts[0] + 1
    _ultimo_ts[0] = ts
    resultado = detector_maos.detect_for_video(imagem_mp, ts)

    todas_maos = []
    if resultado.hand_landmarks:
        for marcacoes, lados in zip(resultado.hand_landmarks, resultado.handedness):
            rotulo = lados[0].category_name if lados else "Right"
            coordenadas = [
                (int(p.x * largura), int(p.y * altura), int(p.z * largura))
                for p in marcacoes
            ]
            info_mao = {"coordenadas": coordenadas}
            if lado_invertido:
                info_mao["lado"] = "Right" if rotulo == "Left" else "Left"
            else:
                info_mao["lado"] = rotulo
            todas_maos.append(info_mao)
        desenhar_maos(img, resultado.hand_landmarks)
    return img, todas_maos


def dedos_levantados(mao):
    dedos = []
    for ponta_dedo in [8, 12, 16, 20]:
        if mao["coordenadas"][ponta_dedo][1] < mao["coordenadas"][ponta_dedo - 2][1]:
            dedos.append(True)
        else:
            dedos.append(False)
    return dedos


def imprime_botoes(img, posicao, letra, tamanho=50, cor_retangulo=None):
    if cor_retangulo is None:
        cor_retangulo = BRANCO
    cv2.rectangle(img, posicao, (posicao[0] + tamanho, posicao[1] + tamanho),
                  cor_retangulo, cv2.FILLED)
    cv2.rectangle(img, posicao, (posicao[0] + tamanho, posicao[1] + tamanho),
                  AZUL, 1)
    cv2.putText(img, letra, (posicao[0] + 15, posicao[1] + 30),
                cv2.FONT_HERSHEY_COMPLEX, 1, PRETO, 2)
    return img


def abrir_aplicativo(nome):
    sistema = platform.system()
    if sistema == "Windows":
        caminhos = {
            "notepad": r"C:\Windows\system32\notepad.exe",
            "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "calc": r"C:\Windows\system32\calc.exe",
        }
        try:
            os.startfile(caminhos[nome])
            return True
        except Exception as erro:
            print(f"Nao consegui abrir {nome}: {erro}")
            return False
    comandos = {
        "notepad": ["gedit"],
        "chrome": ["google-chrome"],
        "calc": ["gnome-calculator"],
    }
    try:
        subprocess.Popen(comandos[nome], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return True
    except FileNotFoundError:
        print(f"Programa de {nome} nao encontrado no Linux. Instale-o para usar o atalho.")
        return False
    except Exception as erro:
        print(f"Nao consegui abrir {nome}: {erro}")
        return False


def fechar_aplicativo(nome):
    sistema = platform.system()
    if sistema == "Windows":
        os.system("TASKKILL /IM notepad.exe")
    else:
        subprocess.run(["pkill", "-f", "gedit"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)


fonte_raw = os.environ.get("VIDEO_SOURCE", "http://localhost:8555/video")
fonte = int(fonte_raw) if fonte_raw.isdigit() else fonte_raw
camera = cv2.VideoCapture(fonte)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not camera.isOpened():
    raise RuntimeError(f"Nao foi possivel abrir a fonte: {fonte!r}. Defina VIDEO_SOURCE (.mp4, URL IP Webcam ou indice da webcam).")
camera.set(cv2.CAP_PROP_FRAME_WIDTH, resolucao_x)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, resolucao_y)


class UltimoFrame:
    def __init__(self, cap):
        self._cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._ok = True
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self._cap.read()
            with self._cond:
                if not ok or frame is None:
                    self._ok = False
                    self._cond.notify_all()
                    break
                self._frame = frame
                self._ts = time.monotonic()
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq=0, timeout=1.0):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or not self._ok or self._stop, timeout=timeout)
            return self._ok, self._frame, self._ts, self._seq

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self._cap.release()


def main():
    global bloco_notas, chrome, calculadora, contador, texto
    global cor_pincel, espessura_pincel, x_quadro, y_quadro, img_quadro

    tem_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    duracao_max = float(os.environ.get("DURACAO_MAX_SEGUNDOS", "0") or 0)
    stream = UltimoFrame(camera)
    last_seq = 0
    last_disp = 0.0
    t_prev = time.monotonic()
    t_inicio = time.monotonic()
    fps = 0.0

    try:
        while True:
            sucesso, img, ts_frame, seq = stream.read(last_seq)
            if not sucesso:
                break
            if img is None or seq == last_seq:
                continue
            last_seq = seq

            img = cv2.flip(img, 1)
            if img.shape[1] != resolucao_x or img.shape[0] != resolucao_y:
                img = cv2.resize(img, (resolucao_x, resolucao_y))

            t0 = time.monotonic()
            img, todas_maos = encontra_coordenadas_maos(img, lado_invertido=True)

            if len(todas_maos) == 1:
                info_dedos_mao1 = dedos_levantados(todas_maos[0])

                if todas_maos[0]["lado"] == "Left":
                    indicador_x, indicador_y, indicador_z = todas_maos[0]["coordenadas"][8]
                    cv2.putText(img, f"Distancia camera: {indicador_z}", (850, 50),
                                cv2.FONT_HERSHEY_COMPLEX, 1, BRANCO, 2)
                    for indice_linha, linha_teclado in enumerate(teclas):
                        for indice, letra in enumerate(linha_teclado):
                            if sum(info_dedos_mao1) <= 1:
                                letra = letra.lower()
                            img = imprime_botoes(img, (offset + indice * 80,
                                                        offset + indice_linha * 80), letra)
                            if (offset + indice * 80 < indicador_x < 100 + indice * 80
                                    and offset + indice_linha * 80 < indicador_y < 100 + indice_linha * 80):
                                img = imprime_botoes(img, (offset + indice * 80,
                                                           offset + indice_linha * 80),
                                                     letra, cor_retangulo=VERDE)
                                if indicador_z < -85:
                                    contador = 1
                                    escreve = letra
                                    img = imprime_botoes(img, (offset + indice * 80,
                                                               offset + indice_linha * 80),
                                                         letra, cor_retangulo=AZUL_CLARO)
                    if contador:
                        contador += 1
                        if contador == 3:
                            texto += escreve
                            contador = 0
                            teclado.press(escreve)

                    if info_dedos_mao1 == [False, False, False, True] and len(texto) > 1:
                        texto = texto[:-1]
                        sleep(0.15)

                    cv2.rectangle(img, (offset, 450), (830, 500), BRANCO, cv2.FILLED)
                    cv2.rectangle(img, (offset, 450), (830, 500), AZUL, 1)
                    cv2.putText(img, texto[-40:], (offset, 480),
                                cv2.FONT_HERSHEY_COMPLEX, 1, PRETO, 2)
                    cv2.circle(img, (indicador_x, indicador_y), 7, AZUL, cv2.FILLED)

                if todas_maos[0]["lado"] == "Right":
                    if info_dedos_mao1 == [True, False, False, False] and bloco_notas == False:
                        bloco_notas = True
                        abrir_aplicativo("notepad")
                    if info_dedos_mao1 == [True, True, False, False] and chrome == False:
                        chrome = True
                        abrir_aplicativo("chrome")
                    if info_dedos_mao1 == [True, True, True, False] and calculadora == False:
                        calculadora = True
                        abrir_aplicativo("calc")
                    if info_dedos_mao1 == [False, False, False, False] and bloco_notas == True:
                        bloco_notas = False
                        fechar_aplicativo("notepad")
                    if info_dedos_mao1 == [True, False, False, True]:
                        break

            if len(todas_maos) == 2:
                info_dedos_mao1 = dedos_levantados(todas_maos[0])
                info_dedos_mao2 = dedos_levantados(todas_maos[1])

                indicador_x, indicador_y, indicador_z = todas_maos[0]["coordenadas"][8]

                if sum(info_dedos_mao2) == 1:
                    cor_pincel = AZUL
                elif sum(info_dedos_mao2) == 2:
                    cor_pincel = VERDE
                elif sum(info_dedos_mao2) == 3:
                    cor_pincel = VERMELHO
                elif sum(info_dedos_mao2) == 4:
                    cor_pincel = BRANCO
                else:
                    img_quadro = np.ones((resolucao_y, resolucao_x, 3), np.uint8) * 255

                espessura_pincel = int(abs(indicador_z)) // 3 + 5
                cv2.circle(img, (indicador_x, indicador_y), espessura_pincel,
                           cor_pincel, cv2.FILLED)

                if info_dedos_mao1 == [True, False, False, False]:
                    if x_quadro == 0 and y_quadro == 0:
                        x_quadro, y_quadro = indicador_x, indicador_y
                    cv2.line(img_quadro, (x_quadro, y_quadro),
                             (indicador_x, indicador_y), cor_pincel, espessura_pincel)
                    x_quadro, y_quadro = indicador_x, indicador_y
                else:
                    x_quadro, y_quadro = 0, 0

                img = cv2.addWeighted(img, 1, img_quadro, 0.2, 0)

            now = time.monotonic()
            dt = now - t_prev
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else (1.0 / dt)
            t_prev = now
            age_ms = (now - ts_frame) * 1000.0
            proc_ms = (now - t0) * 1000.0
            cv2.putText(img, f"FPS:{fps:.1f} age:{age_ms:.0f}ms proc:{proc_ms:.0f}ms",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if tem_display:
                cv2.imshow("Imagem", img)
                cv2.imshow("Quadro", img_quadro)
                tecla = cv2.waitKey(1)
                if tecla == 27:
                    break
            elif (now - last_disp) >= 1.0:
                last_disp = now
                combinado = np.hstack([
                    cv2.resize(img, (640, 360)),
                    cv2.resize(img_quadro, (640, 360)),
                ])
                cv2.imwrite("preview.jpg", combinado)
                print(f"FPS:{fps:.1f} age:{age_ms:.0f}ms proc:{proc_ms:.0f}ms (previa em preview.jpg)")

            if duracao_max > 0 and (now - t_inicio) >= duracao_max:
                print(f"Tempo maximo atingido ({duracao_max:.0f}s). Encerrando.")
                break
    except KeyboardInterrupt:
        pass
    finally:
        detector_maos.close()
        stream.stop()
        if tem_display:
            cv2.destroyAllWindows()
        with open("texto.txt", "w") as arquivo:
            arquivo.write(texto)
        cv2.imwrite("quadro.png", img_quadro)
        print(f"Texto digitado: {texto!r} (salvo em texto.txt)")
        print("Quadro salvo em quadro.png")
        print("Encerrado.")


if __name__ == "__main__":
    main()
