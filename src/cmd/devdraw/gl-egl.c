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
 * surfaceless platform, or the default display), GL 4.5 core, or
 * 3.3 core with ARB_clip_control. gl-tri.c draws into its own
 * framebuffer objects, so the context needs no window.
 */

void	(*glclipcontrol)(GLenum, GLenum);

static EGLDisplay	dpy;
static EGLContext	ctx;

static EGLContext
mkctx(int major, int minor)
{
	EGLint a[] = {
		EGL_CONTEXT_MAJOR_VERSION, major,
		EGL_CONTEXT_MINOR_VERSION, minor,
		EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
		EGL_NONE
	};

	return eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, a);
}

int
glctxinit(char *err, int nerr)
{
	/* Mesa warns about each device it cannot open; it then goes on */
	if(getenv("EGL_LOG_LEVEL") == nil)
		setenv("EGL_LOG_LEVEL", "fatal", 1);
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
	ctx = mkctx(4, 5);
	if(ctx == EGL_NO_CONTEXT)
		ctx = mkctx(3, 3);
	if(ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)){
		snprint(err, nerr, "no OpenGL 3.3 core context");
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

void*
glproc(char *name)
{
	return (void*)eglGetProcAddress(name);
}
