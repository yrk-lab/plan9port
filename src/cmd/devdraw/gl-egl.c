#include <u.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "gl-tri.h"

/*
 * The GL context of gl-tri.c on Linux: EGL with no surface (Mesa's
 * surfaceless platform, or the default display), GL 4.5 core, 3.3
 * core, or 3.1 (the Raspberry Pi 5's V3D), else GLES 2 (glctxes: the
 * Raspberry Pi 3's VC4); gl-tri.c checks the extensions it needs. It
 * draws into its own framebuffer objects, so the context needs no
 * window. $devdrawglctx, a version such as 3.1, or es2, asks for that
 * one alone (for testing).
 *
 * With an X display (glwindisplay) whose EGL can make images of
 * pixmaps (EGL_KHR_image_pixmap, DRI3), the context is made on it
 * instead, so that a window's screen image can be drawn in its own
 * pixmap (glbindwin): nothing is read back for the window.
 */

void	(*glclipcontrol)(GLenum, GLenum);
int	glctxes;

static EGLDisplay	dpy;
static EGLContext	ctx;
static PFNEGLCREATEIMAGEKHRPROC	createimage;
static PFNEGLDESTROYIMAGEKHRPROC	destroyimage;
static void	(*imagetex)(GLenum, void*);

/* an EGL display on X that shares pixmaps, or EGL_NO_DISPLAY */
static EGLDisplay
xdisplay(void)
{
	EGLDisplay d;
	void *nd;
	const char *ext;

	if((nd = glwindisplay()) == nil)
		return EGL_NO_DISPLAY;
	d = eglGetPlatformDisplay(EGL_PLATFORM_X11_KHR, nd, nil);
	if(d == EGL_NO_DISPLAY || !eglInitialize(d, nil, nil))
		return EGL_NO_DISPLAY;
	ext = eglQueryString(d, EGL_EXTENSIONS);
	createimage = (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
	destroyimage = (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");
	imagetex = (void(*)(GLenum, void*))eglGetProcAddress("glEGLImageTargetTexture2DOES");
	if(ext == nil || strstr(ext, "EGL_KHR_image_pixmap") == nil || strstr(ext, "EGL_KHR_surfaceless_context") == nil
	|| createimage == nil || destroyimage == nil || imagetex == nil){
		eglTerminate(d);
		createimage = nil;
		return EGL_NO_DISPLAY;
	}
	return d;
}

static EGLContext
mkctx(int major, int minor)
{
	EGLint a[] = {
		EGL_CONTEXT_MAJOR_VERSION, major,
		EGL_CONTEXT_MINOR_VERSION, minor,
		EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
		EGL_NONE
	};

	if(major*10 + minor < 32)
		a[4] = EGL_NONE;	/* profiles came with 3.2 */
	return eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, a);
}

int
glctxinit(char *err, int nerr)
{
	char *s, *p;

	/* Mesa warns about each device it cannot open; it then goes on */
	if(getenv("EGL_LOG_LEVEL") == nil)
		setenv("EGL_LOG_LEVEL", "fatal", 1);
	dpy = xdisplay();
	if(dpy == EGL_NO_DISPLAY)
		dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nil);
	if(dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nil, nil)){
		dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
		if(dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nil, nil)){
			snprint(err, nerr, "no EGL display");
			return 0;
		}
	}
	if(!eglBindAPI(EGL_OPENGL_API)){
		snprint(err, nerr, "no OpenGL in EGL");
		return 0;
	}
	ctx = EGL_NO_CONTEXT;
	s = getenv("devdrawglctx");
	if(s != nil && (p = strchr(s, '.')) != nil)
		ctx = mkctx(atoi(s), atoi(p+1));
	else if(s == nil){
		ctx = mkctx(4, 5);
		if(ctx == EGL_NO_CONTEXT)
			ctx = mkctx(3, 3);
		if(ctx == EGL_NO_CONTEXT)
			ctx = mkctx(3, 1);
	}
	if(ctx == EGL_NO_CONTEXT && (s == nil || strcmp(s, "es2") == 0) && eglBindAPI(EGL_OPENGL_ES_API)){
		/* GLES 2 with the extensions gl-tri.c checks for (the Raspberry Pi 3's VC4) */
		EGLint a[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };

		ctx = eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, a);
		glctxes = ctx != EGL_NO_CONTEXT;
	}
	if(ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)){
		snprint(err, nerr, "no OpenGL 3.1 or later or GLES 2 context");
		return 0;
	}
	glclipcontrol = (void(*)(GLenum, GLenum))eglGetProcAddress("glClipControl");
	if(glclipcontrol == nil)
		glclipcontrol = (void(*)(GLenum, GLenum))eglGetProcAddress("glClipControlARB");
	return 1;
}

void
glctxacquire(void)
{
	eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx);
}

void
glctxrelease(void)
{
	eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
}

int
glcanbindwin(void)
{
	return createimage != nil;
}

/* tex shows X pixmap buf; h, to unbind */
int
glbindwin(uintptr buf, GLuint tex, void **h)
{
	EGLint a[] = { EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE };
	EGLImageKHR img;

	if(createimage == nil || buf == 0)
		return 0;
	img = createimage(dpy, EGL_NO_CONTEXT, EGL_NATIVE_PIXMAP_KHR, (EGLClientBuffer)buf, a);
	if(img == EGL_NO_IMAGE_KHR)
		return 0;
	while(glGetError() != GL_NO_ERROR)
		;
	glBindTexture(GL_TEXTURE_2D, tex);
	imagetex(GL_TEXTURE_2D, img);
	if(glGetError() != GL_NO_ERROR){
		destroyimage(dpy, img);
		return 0;
	}
	*h = img;
	return 1;
}

void
glunbindwin(void *h)
{
	destroyimage(dpy, h);
}

void*
glproc(char *name)
{
	return (void*)eglGetProcAddress(name);
}
