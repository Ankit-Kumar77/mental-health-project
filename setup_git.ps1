$ErrorActionPreference = "Stop"

# Initialize Git
if (!(Test-Path .git)) {
    git init
    Write-Host "Initialized Git repository."
} else {
    Write-Host "Git repository already exists."
}

# 1. Project Skeleton
git add requirements.txt src/config.py src/__init__.py .gitignore
git commit -m "Initial commit: Project structure and configuration"
Write-Host "Committed: Initial skeleton"

# 2. Core Logic
git add src/data_preprocessing.py src/feature_engineering.py
git commit -m "Feat: Add data preprocessing and feature engineering modules"
Write-Host "Committed: Core logic"

# 3. Models
git add src/models.py src/clustering.py
git commit -m "Feat: Implement Machine Learning models and Clustering logic"
Write-Host "Committed: Models"

# 4. Pipeline & Visualization
git add main.py src/visualization.py src/excel_output.py
git commit -m "Feat: Create main analysis pipeline and visualization tools"
Write-Host "Committed: Pipeline"

# 5. Web Application
git add app.py
git commit -m "Feat: Add Streamlit dashboard for interactive analysis"
Write-Host "Committed: Web App"

# 6. Database
git add src/database.py view_db.py
git commit -m "Feat: Integrate SQLite database for real-time predictions"
Write-Host "Committed: Database"

# 7. Documentation & Assets
git add README.md presentation_script.md
git commit -m "Docs: Update documentation and add presentation script"
Write-Host "Committed: Documentation"

# 8. Everything else (data, outputs)
git add .
git commit -m "Chore: Add datasets and generated outputs"
Write-Host "Committed: Remaining files"

Write-Host "Git history simulation complete!"
