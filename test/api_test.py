import requests

def test_predict_route():
    url = "http://127.0.0.1:5000/predict_route"
    payload = {
        "src": "A",
        "dst": "J"
    }

    response = requests.post(url, json=payload)
    print("Status code:", response.status_code)
    print("Response text:", response.text)
    print("Response JSON:", response.json())

if __name__ == "__main__":
    test_predict_route()