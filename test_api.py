"""Call the two endpoints of the running container and print the answers.
Usage:  python test_api.py            (the container must be running on port 8000)"""
import json
import urllib.request

BASE = "http://localhost:8000"
car = {"Make": "Toyota", "Type": "Camry", "Year": 2016, "Region": "Riyadh", "Engine_Size": 2.5,
       "Mileage": 120000, "Gear_Type": "Automatic", "Origin": "Saudi", "Color": "White", "Fuel_Type": "Gas"}


def post(route, body):
    req = urllib.request.Request(BASE + route, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


print("GET  /                ->", json.loads(urllib.request.urlopen(BASE + "/").read()))
print("POST /predict/price   ->", post("/predict/price", {**car, "Options": "Full"}))
print("POST /predict/options ->", post("/predict/options", {**car, "Price": 55000}))
