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
 * core, or 3.1 (the Raspberry Pi 5's V3D); gl-tri.c checks the
 * extensions it needs. It draws into its own framebuffer objects, so
 * the context needs no window. $devdrawglctx, a version such as 3.1,
 * asks for that one alone (for testing).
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
	if((s = getenv("devdrawglctx")) != nil && (p = strchr(s, '.')) != nil)
		ctx = mkctx(atoi(s), atoi(p+1));
	else{
		ctx = mkctx(4, 5);
		if(ctx == EGL_NO_CONTEXT)
			ctx = mkctx(3, 3);
		if(ctx == EGL_NO_CONTEXT)
			ctx = mkctx(3, 1);
	}
	if(ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)){
		snprint(err, nerr, "no OpenGL 3.1 or later context");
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
