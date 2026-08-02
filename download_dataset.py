import urllib.request
import os

url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
output_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")

print(f"Downloading dataset from {url}...")
urllib.request.urlretrieve(url, output_path)
print(f"Dataset downloaded to {output_path}")
