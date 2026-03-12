from flask import Flask, Response, render_template, jsonify
import cv2
from recognition import generate_frames, status_data

app = Flask(__name__)
cap = cv2.VideoCapture(0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            ret, frame = cap.read()
            if ret:  # ✅ FIX: Only process valid frames
                frame, _ = generate_frames(frame)
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'
            else:
                break  # Webcam failed
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    try:
        return jsonify(status_data[0] if status_data and status_data[0] else {'count': 0, 'students': []})
    except:
        return jsonify({'count': 0, 'students': []})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
