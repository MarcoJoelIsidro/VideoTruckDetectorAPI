# Config servicio

C:\nssm\nssm.exe install MiAPI "C:\apps\miapi\start_api.bat"

rem Directorio de trabajo de la app
C:\nssm\nssm.exe set MiAPI AppDirectory "C:\apps\miapi"

rem Logs (crea la carpeta si no existe)
C:\nssm\nssm.exe set MiAPI AppStdout "C:\apps\miapi\logs\api.out.log"
C:\nssm\nssm.exe set MiAPI AppStderr "C:\apps\miapi\logs\api.err.log"

rem Método de parada: enviar CTRL+C para que FastAPI/Uvicorn cierren limpio
C:\nssm\nssm.exe set MiAPI AppStopMethodConsole 2000
C:\nssm\nssm.exe set MiAPI AppStopMethodSkip 6

rem Inicio automático con Windows
sc config MiAPI start= auto
