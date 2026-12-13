from .flask_app import app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5443, debug=False, use_reloader=False, threaded=True, ssl_context="adhoc")
