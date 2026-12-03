@echo off
color 0B
title Serveur Intelligence Artificielle - Ne pas fermer
echo ==============================================================
echo.
echo           BIENVENUE SUR LE SYSTEME IA PREDICT
echo.
echo ==============================================================
echo.
echo Initialisation du reseau neuronal...
echo Chargement en cours...

cd /d "C:\Users\saaad\Desktop\PROJET APPLICATION IA"

:: Ce petit script attend 2 secondes pour etre sur que le serveur est bien allume,
:: puis il ouvre Google Chrome (ou ton navigateur par defaut) tout seul !
start /b cmd /c "timeout /t 2 >nul & start http://127.0.0.1:5000"

:: Lance l'application Python
python app.py

echo Arret du Serveur...
pause
