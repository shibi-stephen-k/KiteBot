import os, webbrowser
from kiteconnect import KiteConnect

# ==== credentials ====
API_KEY = "c1paxu7a77f87wf7"
API_SECRET = "de307cnmanouhgknjmpk759mmu0fw2zv"

kite = KiteConnect(api_key=API_KEY)
login_url = kite.login_url()

# Auto-open login page
print("Opening Zerodha login in your browser...")
webbrowser.open(login_url)

# Prompt user to paste token in terminal
REQUEST_TOKEN = input("👉 After logging in, copy the 'request_token' from the redirect URL and paste here: ")

# Exchange for access_token
data = kite.generate_session(REQUEST_TOKEN, api_secret=API_SECRET)
ACCESS_TOKEN = data["access_token"]

# Save for later use
os.environ["KITE_API_KEY"] = API_KEY
os.environ["KITE_ACCESS_TOKEN"] = ACCESS_TOKEN

print("\n✅ Kite authentication successful!")
print("ACCESS_TOKEN =", ACCESS_TOKEN)


