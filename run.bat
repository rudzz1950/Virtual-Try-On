@echo off
set PROJECT_ID=project-67b75fc2-12dc-4bad-95d
set REGION=us-central1
set GCS_BUCKET=gs://tryon-test
set PERSON_IMAGE=person.jpg
set PRODUCT_IMAGE=product.jpg

echo Running Virtual Try-On...
echo Project: %PROJECT_ID%
echo Bucket: %GCS_BUCKET%

if not exist "%PERSON_IMAGE%" (
    echo Error: %PERSON_IMAGE% not found. Please add a 'person.jpg' to this folder.
    pause
    exit /b
)

if not exist "%PRODUCT_IMAGE%" (
    echo Error: %PRODUCT_IMAGE% not found. Please add a 'product.jpg' to this folder.
    pause
    exit /b
)

python try_on.py --project_id %PROJECT_ID% --region %REGION% --gcs_bucket %GCS_BUCKET% --person_image %PERSON_IMAGE% --product_image %PRODUCT_IMAGE%
pause
