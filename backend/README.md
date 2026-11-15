# Fitroom HD try-on backend

Optional service behind the app's **HD photo** button. It calls Google Vertex AI
Virtual Try-On server-side, so no cloud credentials ever ship in the APK.

```
POST /v1/tryon            multipart: person, top?, bottom?   ->  image/png
Authorization: Bearer <app token>
GET  /healthz
```

## Deploy to Cloud Run

```bash
PROJECT=your-gcp-project
gcloud services enable aiplatform.googleapis.com run.googleapis.com --project $PROJECT

# Service account with only the Vertex AI User role
gcloud iam service-accounts create fitroom-hd --project $PROJECT
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:fitroom-hd@$PROJECT.iam.gserviceaccount.com --role roles/aiplatform.user

# A random app token (paste the same value into the app: Profile → HD try-on)
TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
printf %s "$TOKEN" | gcloud secrets create fitroom-app-tokens --data-file=- --project $PROJECT
gcloud secrets add-iam-policy-binding fitroom-app-tokens --project $PROJECT \
  --member serviceAccount:fitroom-hd@$PROJECT.iam.gserviceaccount.com --role roles/secretmanager.secretAccessor

gcloud run deploy fitroom-hd --source . --region us-central1 --project $PROJECT \
  --service-account fitroom-hd@$PROJECT.iam.gserviceaccount.com \
  --set-env-vars GCP_PROJECT=$PROJECT,GCP_REGION=us-central1 \
  --set-secrets APP_TOKENS=fitroom-app-tokens:latest \
  --allow-unauthenticated --max-instances 3 --timeout 300
```

Use the printed `https://…run.app` URL and the token in the app.
`--allow-unauthenticated` only opens the endpoint to the internet; every request
still needs a valid app token, and each token is rate limited (`RATE_PER_MINUTE`).

## Run locally

```bash
gcloud auth application-default login
pip install -r requirements.txt
GCP_PROJECT=your-gcp-project APP_TOKENS=dev-token uvicorn main:app --port 8080
```

From the Android emulator the local server is `http://10.0.2.2:8080`.

## Notes

- Costs: each garment is one Vertex try-on call (a top plus a bottom is two calls).
- The model applies one garment per call, so a full outfit is applied top first, then bottom.
- Outputs are returned as-is. The old Streamlit app cropped the bottom 60 px to strip the
  provider watermark and stretched the image back; that distorted results and likely
  breaks the model's terms, so it's gone.
