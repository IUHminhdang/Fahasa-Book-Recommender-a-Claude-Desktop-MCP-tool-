@echo off
echo ========================================
echo FHS Book Recommender Deployment Script
echo ========================================
echo.

REM Set project directory
set PROJECT_DIR=E:\NLP_Project_FHS\fhs_book_recommender
set PYTHON_EXE=E:\NLP_Project_FHS\.venv\Scripts\python.exe

echo [1/3] Starting Gradio Web Interface...
start "Gradio Web Interface" cmd /k "cd /d %PROJECT_DIR% && %PYTHON_EXE% -m app.ui.gradio_app"
echo Gradio interface starting on http://127.0.0.1:7860
echo.

echo [2/3] MCP Server Configuration
echo MCP server is configured for Claude Desktop
echo Config file: %PROJECT_DIR%\claude_desktop_config.json
echo.
echo To use MCP server with Claude Desktop:
echo 1. Copy claude_desktop_config.json to your Claude Desktop config directory
echo    - Windows: %%APPDATA%%\Claude\claude_desktop_config.json
echo    - Mac: ~/Library/Application Support/Claude/claude_desktop_config.json
echo    - Linux: ~/.config/Claude/claude_desktop_config.json
echo 2. Restart Claude Desktop
echo.

echo [3/3] Testing MCP Server...
echo Testing MCP server health check...
%PYTHON_EXE% -c "import sys; sys.path.insert(0, r'%PROJECT_DIR%'); from app.mcp_server.server import health_check; print(health_check())"
echo.

echo ========================================
echo Deployment Complete!
echo ========================================
echo.
echo Gradio Web Interface: http://127.0.0.1:7860
echo MCP Server: Configured for Claude Desktop
echo.
echo Press any key to close this window...
pause >nul
