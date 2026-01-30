# Virtual Clothing Try-On

This project is a sophisticated Streamlit-based web application that leverages Google Cloud's Vertex AI to perform virtual try-on for both images and videos. It allows users to visualize how different garments (tops and bottoms) look on a person.

## 🌟 Features

*   **Virtual Try-On for Images**: Upload a photo of a person and garment images to generate a realistic try-on result.
*   **Virtual Try-On for Videos**: Process video files frame-by-frame to apply virtual garments to moving subjects.
*   **High-Quality Output**: Includes automatic upscaling to 4K resolution using Lanczos resampling.
*   **Watermark Removal**: Automatically crops vendor watermarks from generated images.
*   **Google Cloud Integration**: Seamlessly integrates with Vertex AI for inference and Google Cloud Storage (GCS) for asset handling.
*   **Flexible Authentication**: Supports multiple authentication methods including Service Account JSON, `gcloud` CLI, and direct Access Tokens.
*   **Modern UI**: Features a custom dark-themed, responsive user interface built with Streamlit.

## 🧠 System Architecture Mind Map

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#ffcc00', 'edgeLabelBackground':'#ffffff', 'tertiaryColor': '#fff', 'mainBkg': '#222', 'nodeBorder': '#fff', 'lineColor': '#fff', 'textColor': '#fff'}}}%%
mindmap
  root((Virtual Clothing App))
    UI_Layer
      Streamlit Framework
      Custom CSS Theme
      Sidebar Config
      Tabs
        Image Studio
        Video Studio
    Authentication
      Service Account JSON
      gcloud CLI Auto-Auth
      Manual Access Token
    Core_Logic
      Image Processing
        PIL Manipulation
        Base64 Encoding
        Upscaling (Lanczos)
        Watermark Removal
      Video Processing
        OpenCV Capture
        Frame Extraction
        Re-encoding (MP4)
      API_Interaction
        Vertex AI Prediction
        Google Cloud Storage
    Output
      4K Resolution Images
      Processed Videos
      Downloadable Assets
```

## 🚀 Installation & Setup

### Prerequisites

1.  **Python 3.8+** installed.
2.  **Google Cloud Platform (GCP) Project** with:
    *   Vertex AI API enabled.
    *   Google Cloud Storage enabled.
    *   Service Account with appropriate permissions (Storage Admin, Vertex AI User).

### Steps

1.  **Clone the Repository**:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: Ensure `requirements.txt` includes: `streamlit`, `google-auth`, `requests`, `Pillow`, `opencv-python-headless`, `numpy`)*

3.  **Configuration**:
    *   Place your `service_account.json` in the root directory (optional, for auto-load).
    *   Alternatively, you can upload it via the UI or use the `gcloud` CLI.

4.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```

## 📖 Usage Guide

### 1. Configuration (Sidebar)
*   **Auth**: Upload your GCP Service Account JSON or paste an Access Token.
*   **Project Settings**: Enter your GCP Project ID, Region (`us-central1`), and GCS Bucket name.

### 2. Image Studio
1.  **Upload Person**: Upload a clear photo of the person.
2.  **Choose Garments**: Upload a Top image, a Bottom image, or both.
3.  **Generate**: Click "✨ GENERATE IMAGE".
4.  **Result**: The app will display the generated image, vertically upscaled to 4K, with an option to download.

### 3. Video Studio
1.  **Upload Video**: Upload an MP4 video of the person.
2.  **Choose Garments**: Upload Top/Bottom garment images.
3.  **Generate**: Click "✨ GENERATE VIDEO".
4.  **Process**: The app extracts frames (1 FPS by default for demo purposes), applies the try-on to each frame, and reconstructs the video.

### 4. CLI Usage (try_on.py)
For programmatic or batch usage, use the command-line interface:
```bash
python try_on.py --gcs_bucket gs://your-bucket --person_image person.jpg --product_image garment.jpg
```

**Arguments:**
| Argument | Required | Description |
|----------|----------|-------------|
| `--project_id` | No | GCP Project ID (auto-detected if using gcloud CLI) |
| `--region` | No | GCP Region (default: `us-central1`) |
| `--gcs_bucket` | Yes | GCS Bucket URI (e.g., `gs://my-bucket`) |
| `--person_image` | Yes | Path to the person's image |
| `--product_image` | Yes | Path to the garment image |

## 📂 File Structure

*   `app.py`: Main Streamlit application with UI and core try-on logic.
*   `try_on.py`: Command-line interface (CLI) script for programmatic API access.
*   `run.bat`: Windows batch script to launch the Streamlit app easily.
*   `requirements.txt`: Python dependencies.
*   `.token`: Caches the last used access token (auto-generated).

### 📚 Documentation
*   `ReadMe.md`: This documentation file.
*   `auth_guide.md`: Detailed Google Cloud authentication setup guide.
*   `gcp_setup_guide.md`: Step-by-step GCP project configuration instructions.
*   `n8n_guide.md`: Guide for integrating with n8n workflow automation.

## 🔧 Technical Details

*   **API Endpoint**: Uses the `virtual-try-on-preview-08-04` model on Vertex AI.
*   **Image Handling**: Converts all inputs to Base64/RGB before sending to the API. Handles oversized images by thumbnailing to 4096px.
*   **Video Handling**: Uses `cv2` (OpenCV) to read video properties. Currently implements a robust frame-by-frame processing loop that handles API failures gracefully by preserving the original frame.
