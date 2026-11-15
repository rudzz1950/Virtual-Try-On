package com.fitroom.app.hd

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.fitroom.app.data.HdBackendConfig
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.asRequestBody
import okhttp3.RequestBody.Companion.toRequestBody

/**
 * Client for the optional HD try-on backend (backend/ in this repo), which runs
 * Google Vertex AI Virtual Try-On server-side. Cloud credentials never touch
 * the phone; the app only holds the backend URL and an app token.
 */
class HdTryOnClient {
    private val http = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(150, TimeUnit.SECONDS)   // generation takes ~10–40 s per garment
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    class HdError(message: String) : IOException(message)

    suspend fun generate(config: HdBackendConfig, person: Bitmap, topImage: File?, bottomImage: File?): Bitmap = withContext(Dispatchers.IO) {
        if (!config.isConfigured) throw HdError("Set up the HD backend in Profile → HD try-on first.")
        require(topImage != null || bottomImage != null) { "choose a garment" }
        val personJpeg = ByteArrayOutputStream().also { person.compress(Bitmap.CompressFormat.JPEG, 92, it) }.toByteArray()
        val png = "image/png".toMediaType()
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("person", "person.jpg", personJpeg.toRequestBody("image/jpeg".toMediaType()))
            .apply {
                topImage?.let { addFormDataPart("top", "top.png", it.asRequestBody(png)) }
                bottomImage?.let { addFormDataPart("bottom", "bottom.png", it.asRequestBody(png)) }
            }
            .build()
        val request = Request.Builder()
            .url("${config.url}/v1/tryon")
            .header("Authorization", "Bearer ${config.token}")
            .post(body)
            .build()
        http.newCall(request).execute().use { resp ->
            val bytes = resp.body?.bytes() ?: ByteArray(0)
            if (!resp.isSuccessful) {
                val detail = bytes.decodeToString().take(200)
                throw HdError(when (resp.code) {
                    401, 403 -> "The HD backend rejected the app token."
                    429 -> "HD try-on limit reached; try again later."
                    else -> "HD try-on failed (${resp.code}). $detail"
                })
            }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: throw HdError("The backend returned an unreadable image.")
        }
    }
}
