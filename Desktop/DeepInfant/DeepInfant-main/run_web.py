import uvicorn
import os
from pathlib import Path

if __name__ == '__main__':
    project_dir = Path(__file__).resolve().parent
    os.chdir(project_dir)
    # Start server on localhost:8001
    uvicorn.run('web.app:app', host='127.0.0.1', port=8001, reload=False)
