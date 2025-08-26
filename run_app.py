import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError:
        print("❌ Error installing requirements")
        return False
    return True

def run_streamlit():
    """Run the Streamlit app"""
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py", "--server.port", "8501"])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"❌ Error running app: {e}")

if __name__ == "__main__":
    print("�� Starting AI Resume Screening System...")
    
    # Check if requirements are installed
    if install_requirements():
        print("🌐 Launching Streamlit app...")
        run_streamlit()
    else:
        print("❌ Failed to install requirements. Please install manually:")
        print("pip install -r requirements.txt")
