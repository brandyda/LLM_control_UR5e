import pyaudio
import wave
import threading
from test import audio2txt

def get_audio(filepath):
    print("按下回车键开始录音...")

    input()   # 等待第一次回车
    print("开始录音... 再次按回车键停止录音。")

    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000

    p = pyaudio.PyAudio()

    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK
    )

    frames = []
    recording = True

    # 单独线程监听第二次回车键
    def wait_for_enter():
        nonlocal recording
        input()
        recording = False

    threading.Thread(target=wait_for_enter, daemon=True).start()

    # 主线程持续录音
    while recording:
        data = stream.read(CHUNK)
        frames.append(data)

    # 停止与关闭音频流
    stream.stop_stream()
    stream.close()
    p.terminate()

    # 保存音频
    with wave.open(filepath, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)

        wf.writeframes(b''.join(frames))

