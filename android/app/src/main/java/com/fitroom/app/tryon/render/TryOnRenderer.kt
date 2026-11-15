package com.fitroom.app.tryon.render

import android.graphics.Bitmap
import android.graphics.Matrix
import android.opengl.GLES30.*
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/** One garment part ready to draw: triangles in frame pixels + its texture. */
class MeshPart(val textureKey: String, val bitmap: Bitmap, val vertices: FloatArray, val vertexCount: Int)

/** Everything needed to draw one frame. Immutable once submitted. */
class FrameState(
    val frame: Bitmap,
    val parts: List<MeshPart>,
    val occluders: FloatArray?,
    val mask: ByteBuffer?,
    val maskWidth: Int,
    val maskHeight: Int,
    val mirrored: Boolean,
)

/**
 * Draws the camera frame, then each garment part as a textured mesh lit by the
 * frame's own shading (local luminance ÷ blurred luminance, so folds and
 * shadows on the body show through), then re-draws hands/forearms from the
 * camera image where the person mask says they are.
 */
class TryOnRenderer : GLSurfaceView.Renderer {
    private val pending = AtomicReference<FrameState?>(null)
    private var current: FrameState? = null
    private val snapshotRequest = AtomicReference<((Bitmap) -> Unit)?>(null)

    private var viewW = 1; private var viewH = 1
    private var bgProgram = 0; private var garmentProgram = 0; private var occProgram = 0
    private var frameTex = 0; private var maskTex = 0
    private var frameTexW = 0; private var frameTexH = 0; private var maskTexW = 0; private var maskTexH = 0
    private val textures = HashMap<String, Int>()
    private var vbo = 0
    private var scratch: FloatBuffer = alloc(4096)

    /** Strength of shading transfer from the camera image (0 = flat garment). */
    @Volatile var shading = 0.75f

    fun submit(state: FrameState) = pending.set(state)

    /** Captures the next rendered frame (with the garment) as a bitmap. */
    fun requestSnapshot(callback: (Bitmap) -> Unit) = snapshotRequest.set(callback)

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        bgProgram = Gl.program(VERT, FRAG_BG)
        garmentProgram = Gl.program(VERT, FRAG_GARMENT)
        occProgram = Gl.program(VERT, FRAG_OCCLUDER)
        val ids = IntArray(3).also { glGenTextures(2, it, 0); glGenBuffers(1, it, 2) }
        frameTex = ids[0]; maskTex = ids[1]; vbo = ids[2]
        textures.clear(); frameTexW = 0; maskTexW = 0
        glClearColor(0.07f, 0.07f, 0.08f, 1f)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = width; viewH = height
        glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        pending.getAndSet(null)?.let { current = it }
        glClear(GL_COLOR_BUFFER_BIT)
        val s = current ?: return
        val fw = s.frame.width.toFloat(); val fh = s.frame.height.toFloat()

        uploadFrame(s.frame)
        // Aspect-fill the frame into the view; mirror for the selfie camera.
        val imgAspect = fw / fh; val viewAspect = viewW.toFloat() / viewH
        var sx = 1f; var sy = 1f
        if (imgAspect > viewAspect) sx = imgAspect / viewAspect else sy = viewAspect / imgAspect
        if (s.mirrored) sx = -sx

        glEnable(GL_BLEND)
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)  // textures are premultiplied

        // 1. Camera frame.
        glUseProgram(bgProgram)
        setCommon(bgProgram, fw, fh, sx, sy)
        bindTex(bgProgram, "uFrame", 0, frameTex)
        draw(floatArrayOf(0f, 0f, 0f, 0f, fw, 0f, 1f, 0f, 0f, fh, 0f, 1f, fw, 0f, 1f, 0f, fw, fh, 1f, 1f, 0f, fh, 0f, 1f), 6)

        // 2. Garment parts, in submission order (bottoms, torso, sleeves).
        val live = HashSet<String>()
        glUseProgram(garmentProgram)
        setCommon(garmentProgram, fw, fh, sx, sy)
        glUniform1f(glGetUniformLocation(garmentProgram, "uShade"), shading)
        bindTex(garmentProgram, "uFrame", 1, frameTex)
        for (part in s.parts) {
            live += part.textureKey
            val tex = textures.getOrPut(part.textureKey) { uploadGarment(part.bitmap) }
            bindTex(garmentProgram, "uTex", 0, tex)
            draw(part.vertices, part.vertexCount)
        }
        // Free textures of garments no longer worn.
        textures.keys.filter { it !in live }.forEach { k -> glDeleteTextures(1, intArrayOf(textures.remove(k)!!), 0) }

        // 3. Hands / forearms back on top, cut out by the person mask.
        val occ = s.occluders
        if (occ != null && occ.isNotEmpty() && s.mask != null) {
            uploadMask(s.mask, s.maskWidth, s.maskHeight)
            glUseProgram(occProgram)
            setCommon(occProgram, fw, fh, sx, sy)
            bindTex(occProgram, "uFrame", 0, frameTex)
            bindTex(occProgram, "uMask", 1, maskTex)
            // Occluder geometry carries positions only; reuse them as (pos, pos) vertices.
            val v = FloatArray(occ.size * 2)
            for (i in 0 until occ.size / 2) {
                v[i * 4] = occ[i * 2]; v[i * 4 + 1] = occ[i * 2 + 1]; v[i * 4 + 2] = 0f; v[i * 4 + 3] = 0f
            }
            draw(v, occ.size / 2)
        }

        snapshotRequest.getAndSet(null)?.let { it(readPixels()) }
    }

    private fun setCommon(program: Int, fw: Float, fh: Float, sx: Float, sy: Float) {
        glUniform2f(glGetUniformLocation(program, "uImageSize"), fw, fh)
        glUniform2f(glGetUniformLocation(program, "uScale"), sx, sy)
    }

    private fun bindTex(program: Int, name: String, unit: Int, tex: Int) {
        glActiveTexture(GL_TEXTURE0 + unit)
        glBindTexture(GL_TEXTURE_2D, tex)
        glUniform1i(glGetUniformLocation(program, name), unit)
    }

    private fun draw(data: FloatArray, vertexCount: Int) {
        if (vertexCount == 0) return
        val floats = vertexCount * 4
        if (scratch.capacity() < floats) scratch = alloc(floats * 2)
        scratch.clear(); scratch.put(data, 0, floats); scratch.flip()
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, floats * 4, scratch, GL_STREAM_DRAW)
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 2, GL_FLOAT, false, 16, 0)
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 2, GL_FLOAT, false, 16, 8)
        glDrawArrays(GL_TRIANGLES, 0, vertexCount)
    }

    private fun uploadFrame(bmp: Bitmap) {
        glBindTexture(GL_TEXTURE_2D, frameTex)
        if (bmp.width != frameTexW || bmp.height != frameTexH) {
            GLUtils.texImage2D(GL_TEXTURE_2D, 0, bmp, 0)
            frameTexW = bmp.width; frameTexH = bmp.height
        } else {
            GLUtils.texSubImage2D(GL_TEXTURE_2D, 0, 0, 0, bmp)
        }
        // Mip levels give the blurred luminance used for shading.
        glGenerateMipmap(GL_TEXTURE_2D)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        clampEdges()
    }

    private fun uploadMask(buf: ByteBuffer, w: Int, h: Int) {
        glBindTexture(GL_TEXTURE_2D, maskTex)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        buf.position(0)
        if (w != maskTexW || h != maskTexH) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, w, h, 0, GL_RED, GL_UNSIGNED_BYTE, buf)
            maskTexW = w; maskTexH = h
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_BYTE, buf)
        }
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        clampEdges()
    }

    private fun uploadGarment(bmp: Bitmap): Int {
        val id = IntArray(1).also { glGenTextures(1, it, 0) }[0]
        glBindTexture(GL_TEXTURE_2D, id)
        GLUtils.texImage2D(GL_TEXTURE_2D, 0, bmp, 0)
        glGenerateMipmap(GL_TEXTURE_2D)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        clampEdges()
        return id
    }

    private fun clampEdges() {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    }

    private fun readPixels(): Bitmap {
        val buf = ByteBuffer.allocateDirect(viewW * viewH * 4).order(ByteOrder.nativeOrder())
        glReadPixels(0, 0, viewW, viewH, GL_RGBA, GL_UNSIGNED_BYTE, buf)
        val bmp = Bitmap.createBitmap(viewW, viewH, Bitmap.Config.ARGB_8888)
        bmp.copyPixelsFromBuffer(buf)
        // GL rows start at the bottom.
        return Bitmap.createBitmap(bmp, 0, 0, viewW, viewH, Matrix().apply { preScale(1f, -1f) }, false)
    }

    private fun alloc(floats: Int): FloatBuffer =
        ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    private companion object {
        const val VERT = """#version 300 es
            layout(location = 0) in vec2 aPos;   // frame pixels
            layout(location = 1) in vec2 aUV;
            uniform vec2 uImageSize;
            uniform vec2 uScale;
            out vec2 vUV;
            out vec2 vFrameUV;
            void main() {
                vec2 n = aPos / uImageSize;
                vUV = aUV;
                vFrameUV = n;
                gl_Position = vec4((n.x * 2.0 - 1.0) * uScale.x, (1.0 - n.y * 2.0) * uScale.y, 0.0, 1.0);
            }"""

        const val FRAG_BG = """#version 300 es
            precision mediump float;
            in vec2 vUV; in vec2 vFrameUV;
            uniform sampler2D uFrame;
            out vec4 color;
            void main() { color = vec4(texture(uFrame, vUV).rgb, 1.0); }"""

        const val FRAG_GARMENT = """#version 300 es
            precision mediump float;
            in vec2 vUV; in vec2 vFrameUV;
            uniform sampler2D uTex;
            uniform sampler2D uFrame;
            uniform float uShade;
            out vec4 color;
            const vec3 LUMA = vec3(0.299, 0.587, 0.114);
            void main() {
                vec4 g = texture(uTex, vUV);
                if (g.a < 0.004) discard;
                float lf = dot(texture(uFrame, vFrameUV).rgb, LUMA);
                float lb = dot(textureLod(uFrame, vFrameUV, 5.0).rgb, LUMA);
                float shade = clamp((lf + 0.04) / (lb + 0.04), 0.62, 1.3);
                g.rgb *= mix(1.0, shade, uShade);
                color = g;
            }"""

        const val FRAG_OCCLUDER = """#version 300 es
            precision mediump float;
            in vec2 vUV; in vec2 vFrameUV;
            uniform sampler2D uFrame;
            uniform sampler2D uMask;
            out vec4 color;
            void main() {
                float a = smoothstep(0.35, 0.75, texture(uMask, vFrameUV).r);
                color = vec4(texture(uFrame, vFrameUV).rgb * a, a);
            }"""
    }
}

internal object Gl {
    fun program(vs: String, fs: String): Int {
        val p = glCreateProgram()
        glAttachShader(p, shader(GL_VERTEX_SHADER, vs))
        glAttachShader(p, shader(GL_FRAGMENT_SHADER, fs))
        glLinkProgram(p)
        val ok = IntArray(1).also { glGetProgramiv(p, GL_LINK_STATUS, it, 0) }[0]
        check(ok == GL_TRUE) { "link failed: ${glGetProgramInfoLog(p)}" }
        return p
    }

    private fun shader(type: Int, src: String): Int {
        val s = glCreateShader(type)
        glShaderSource(s, src.trimIndent())
        glCompileShader(s)
        val ok = IntArray(1).also { glGetShaderiv(s, GL_COMPILE_STATUS, it, 0) }[0]
        check(ok == GL_TRUE) { "shader compile failed: ${glGetShaderInfoLog(s)}" }
        return s
    }
}
