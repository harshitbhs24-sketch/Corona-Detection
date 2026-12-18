
import subprocess
import os
import sys
import time

import webbrowser

def run_app():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    frontend_dir = os.path.join(root_dir, 'frontend')
    
    print("===================================================")
    print("   Starting Corona Detection Web App System")
    print("===================================================")

    # 1. Start Backend
    print("[Launcher] Starting Backend (FastAPI)...")
    backend_env = os.environ.copy()
    backend_env["PYTHONPATH"] = root_dir
    
    backend_process = subprocess.Popen(
        [sys.executable, "backend/api.py"],
        cwd=root_dir,
        env=backend_env
    )

    # 2. Start Frontend
    print("[Launcher] Starting Frontend (React/Vite)...")
    frontend_cmd = "npm run dev"
    if sys.platform == "win32":
        frontend_cmd = "npm.cmd run dev"
        
    frontend_process = subprocess.Popen(
        frontend_cmd,
        cwd=frontend_dir,
        shell=True 
    )

    print("\n[Launcher] 🚀 Systems online! Access the app at: http://localhost:5173")
    print("[Launcher] Press Ctrl+C here to stop all servers.\n")

    # 3. Open Browser
    try:
        time.sleep(3) # Wait for servers to spin up
        print("[Launcher] Opening Browser...")
        webbrowser.open("http://localhost:5173")
    except Exception:
        pass
    
    try:
        while True:
            time.sleep(1)
            if backend_process.poll() is not None:
                print("[Launcher] ❌ Backend Stopped unexpectedly.")
                break
            if frontend_process.poll() is not None:
                print("[Launcher] ❌ Frontend Stopped unexpectedly.")
                break
    except KeyboardInterrupt:
        print("\n[Launcher] Shutting down...")
    finally:
        # Cleanup Backend
        backend_process.terminate()
        
        # Cleanup Frontend
        if sys.platform == "win32":
            # Force kill the process tree containing the shell and npm
            subprocess.run(f"taskkill /F /T /PID {frontend_process.pid}", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            frontend_process.terminate()
            
        print("[Launcher] Cleanup Complete. Goodbye!")

if __name__ == "__main__":
    run_app()
