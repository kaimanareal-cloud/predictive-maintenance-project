# Run this script AFTER creating an empty repo on GitHub named: predictive-maintenance-project
# Go to: https://github.com/new → name it "predictive-maintenance-project" → DO NOT add README or .gitignore → Create

git init
git add .
git commit -m "Initial commit - Predictive Maintenance ML Project"
git branch -M main
git remote add origin https://github.com/kaimanareal-cloud/predictive-maintenance-project.git
git push -u origin main

Write-Host "Done! Visit https://github.com/kaimanareal-cloud/predictive-maintenance-project" -ForegroundColor Green
