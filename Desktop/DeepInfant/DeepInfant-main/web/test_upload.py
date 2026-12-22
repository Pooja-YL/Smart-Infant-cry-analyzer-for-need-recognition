import requests

url = 'http://127.0.0.1:8000/predict'
files = {'file': open('Data/hungry/2a0e6a88-b049-4f46-a3d6-d73ffae470d5-1430770144865-1.7-m-04-hu.wav','rb')}
resp = requests.post(url, files=files)
print('status', resp.status_code)
print(resp.json())
