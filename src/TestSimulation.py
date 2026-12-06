import base64

import cv2
import eventlet
import eventlet.wsgi
import numpy as np
import socketio
from flask import Flask
from tensorflow.keras.models import load_model

from data_preprocessing import preprocess

SPEED_LIMIT = 10

sio = socketio.Server()
app = Flask(__name__)
model = None


def decode_image(data):
    buffer = np.frombuffer(base64.b64decode(data), np.uint8)
    img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def send_control(steering, throttle):
    sio.emit('steer', data={'steering_angle': str(steering), 'throttle': str(throttle)}, skip_sid=True)


@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)


@sio.on('telemetry')
def telemetry(sid, data):
    if not data:
        sio.emit('manual', data={}, skip_sid=True)
        return

    img = preprocess(decode_image(data['image']))
    steering = float(model.predict(np.array([img]), verbose=0)[0][0])
    speed = float(data['speed'])
    throttle = 1.0 - speed / SPEED_LIMIT

    print(f'{steering:.4f} {throttle:.4f} {speed:.2f}')
    send_control(steering, throttle)


if __name__ == '__main__':
    model = load_model('models/model.h5', compile=False)
    app = socketio.WSGIApp(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app, log_output=False)
