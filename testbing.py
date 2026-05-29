import os
import requests

key = os.getenv("BING_KEY")
endpoint = "https://api.bing.microsoft.com/v7.0/search"

resp = requests.get(
    endpoint, headers={"Ocp-Apim-Subscription-Key": key}, params={"q": "Microsoft"}
)

print("Status:", resp.status_code)
print(resp.text[:500])
