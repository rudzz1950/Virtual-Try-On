# Using Google Virtual Try-On in n8n

The current `app.py` is a **Streamlit User Interface**, so it cannot be directly "plugged in" to n8n as a node. However, you can easily replicate the **logic** in n8n because the core functionality is just a REST API call to Google Vertex AI.

Here is how to rebuild this workflow in n8n.

## 1. Prerequisites

You need the same Google Cloud setup as the Python app:
*   **Project ID**
*   **Service Account JSON** (or configured credentials in n8n)
*   **Google Cloud Storage Bucket** (for staging/output)

## 2. n8n Workflow Structure

You will need a workflow that looks like this:

`[Trigger] -> [Read Images] -> [Encode to Base64] -> [HTTP Request (Vertex AI)] -> [Save Result]`

### Step-by-Step Node Configuration

#### A. Authentication
You can use n8n's built-in **Google Cloud Platform** credential type.
*   Create a generic "Google API" credential in n8n using your Service Account JSON.
*   This will handle the "Bearer Token" generation automatically if you use the HTTP Request node with "Predefined Credential Type".

#### B. The HTTP Request Node (The Core)
This replaces the `generate_tryon_api` function in python.

*   **Method**: `POST`
*   **URL**: 
    ```
    https://us-central1-aiplatform.googleapis.com/v1/projects/[YOUR_PROJECT_ID]/locations/us-central1/publishers/google/models/virtual-try-on-preview-08-04:predict
    ```
*   **Authentication**: Select "Generic Credential Type" -> "Header Auth" (if manually managing token) OR use n8n's Google Auth. 
    *   *Simpler way:* Use a "Service Account" credential in n8n and set the scope to `https://www.googleapis.com/auth/cloud-platform`.
*   **Headers**:
    *   `Content-Type`: `application/json; charset=utf-8`
*   **Body Parameter** (JSON):
    You need to construct the JSON payload. In n8n, use an **Expression** to insert your Base64 strings.

    ```json
    {
      "instances": [
        {
          "personImage": {
            "image": {
              "bytesBase64Encoded": "{{ $json.person_base64 }}"
            }
          },
          "productImages": [
            {
              "image": {
                "bytesBase64Encoded": "{{ $json.garment_base64 }}"
              }
            }
          ]
        }
      ],
      "parameters": {
        "sampleCount": 1,
        "storageUri": "gs://[YOUR_BUCKET_NAME]/n8n-output"
      }
    }
    ```

#### C. Handling Images (Base64)
The Google API requires `bytesBase64Encoded` strings, not raw binary files.
1.  **Read Binary File**: Use "Read Binary File" or "HTTP Request" (GET) to get the image data.
2.  **Code Node (Javascript)**: n8n passes binary data as buffers. You might need a small Code node to convert binary to a Base64 string for the JSON body.
    ```javascript
    // Example n8n Code Node to convert binary 'data' property to base64 string
    const personImage = items[0].binary.person.data; // access binary data
    const garmentImage = items[0].binary.garment.data;
    
    return [
        {
            json: {
                person_base64: personImage, // n8n often keeps this as base64 string automatically in .data
                garment_base64: garmentImage
            }
        }
    ];
    ```
    *(Note: n8n binary objects usually store the content as a Base64 string in the `data` field already, so you might just need to reference `{{ $binary.person.data }}` directly!)*

### 3. Alternative: Run as a Microservice
If recreating the logic in n8n nodes is too complex, you can converting this `app.py` into a **FastAPI** backend (api.py).
1.  Strip out the Streamlit UI code.
2.  Expose `POST /generate` that takes file uploads.
3.  Run this `api.py` on a server (e.g., RunPod, Cloud Run).
4.  In n8n, simply use **HTTP Request** to post images to your `https://your-server.com/generate`.

This is often easier if you want to keep the Python logic (like the OpenCV video processing) which is hard to do in n8n.
