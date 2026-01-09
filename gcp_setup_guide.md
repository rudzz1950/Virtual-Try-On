# How to Get Your GCP Project ID and GCS Bucket

## 1. Get Your Project ID

1.  **Open Google Cloud Console**: Go to [console.cloud.google.com](https://console.cloud.google.com/).
2.  **Select Project**: Click the project dropdown menu at the top left (next to the "Google Cloud" logo).
3.  **Find the ID**:
    *   A window will pop up listing your projects.
    *   Look for the **ID** column (next to the Project Name).
    *   Copy that ID (e.g., `my-project-12345`). **Do not use the Name, use the ID.**

## 2. Get (or Create) a GCS Bucket

1.  **Go to Cloud Storage**: In the search bar at the top of the console, type "Buckets" or "Cloud Storage" and select **Buckets**.
2.  **Create a Bucket** (if you don't have one):
    *   Click **CREATE** (top of the screen).
    *   **Name your bucket**: Enter a globally unique name (e.g., `my-tryon-test-bucket-aniru`).
    *   **Choose Region**: Select `Region` and choose `us-central1` (or the same region you plan to use for the API).
    *   Click **CREATE**.
3.  **Get the URI**:
    *   Once created, your bucket name is the URI.
    *   Format: `gs://YOUR_BUCKET_NAME` (e.g., `gs://my-tryon-test-bucket-aniru`).

## 3. Enable the Vertex AI API (If not done)

1.  Search for **Top AI Products** or **Vertex AI API** in the top search bar.
2.  Click **ENABLE** if it is not already enabled.

## 4. Run the Script

Once you have these, run the command in your terminal:

```powershell
python try_on.py --project_id YOUR_PROJECT_ID --gcs_bucket gs://YOUR_BUCKET_NAME --person_image path/to/person.jpg --product_image path/to/product.jpg
```
