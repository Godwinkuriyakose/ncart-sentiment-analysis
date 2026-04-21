from pyngrok import ngrok, conf
import sys

# ✅ OPTIONAL: specify ngrok path if auto-install fails
# Uncomment and edit if needed
# conf.get_default().ngrok_path = r"C:\ngrok\ngrok.exe"

# ✅ Paste your NEW ngrok auth token here
NGROK_TOKEN = "3AFIzk6L54pg3X6JHJWk4jy3xFN_4TiB3Vd2QGEozMxtUnrH4"


def start_tunnel(port=8501):
    try:
        print("\n🔌 Starting ngrok tunnel...\n")

        # Set auth token
        ngrok.set_auth_token(NGROK_TOKEN)

        # Start tunnel
        public_url = ngrok.connect(port)

        print("=" * 60)
        print("🌍 SHARE THIS LINK WITH FRIENDS:")
        print(public_url)
        print("=" * 60)

        print("✅ App is live!")
        print("📱 Send the link via WhatsApp / Telegram")
        print("⚠ Keep this terminal OPEN to stay connected")
        print("\nPress ENTER to stop sharing...\n")

        input()

        ngrok.disconnect(public_url.public_url)
        ngrok.kill()

        print("🔴 Sharing stopped.")

    except Exception as e:
        print("\n❌ ERROR:", e)
        print("\nPossible fixes:")
        print("• Check internet connection")
        print("• Make sure ngrok is installed")
        print("• Verify your auth token")
        print("• Try running as administrator")
        sys.exit(1)


if __name__ == "__main__":
    start_tunnel(8501)