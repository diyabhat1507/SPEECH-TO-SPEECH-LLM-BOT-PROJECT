from flask import Flask, request, jsonify, render_template
import threading
import sys
import os
import webbrowser

# Import generate_response from main.py
from main import generate_response

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_text = data.get('text', '')
    response = generate_response(user_text)
    return jsonify({'response': response})

def open_browser():
    webbrowser.open_new('http://localhost:5000/')

if __name__ == '__main__':
    threading.Timer(1.0, open_browser).start()
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
