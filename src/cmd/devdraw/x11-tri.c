#include <u.h>
#include "x11-inc.h"
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include <thread.h>
#include "x11-memdraw.h"

/*
 * Triangles and video into an image with an X pixmap: draw into the
 * in-memory bits, in bands of rows shared out among procs.
 * Bands touch disjoint pixels of dst and the depth buffer, so the
 * result is that of one _memtridraw or _memyuvdraw.
 */

enum
{
	Minband	= 16,	/* rows */
	Minarea	= 64*64,	/* pixels: smaller areas are not split */
	Maxproc	= 16,
};

typedef struct Job Job;
struct Job
{
	Memtriparam	*par;
	Memyuvparam	*video;	/* the job instead, if not nil */
	Rectangle	r;
	Point	zoff;
	int	nband;
	int	h;	/* rows per band */
	int	next;
	Lock	lk;
};

static Channel	*jobc, *donec;
static int	nhelp;

static void
bands(Job *j)
{
	Rectangle r;
	int b;

	for(;;){
		lock(&j->lk);
		b = j->next++;
		unlock(&j->lk);
		if(b >= j->nband)
			return;
		r = j->r;
		r.min.y += b*j->h;
		if(r.min.y + j->h < r.max.y)
			r.max.y = r.min.y + j->h;
		if(j->video != nil)
			_memyuvdraw(j->video, r);
		else
			_memtridraw(j->par, r, j->zoff);
	}
}

static void
helper(void *v)
{
	USED(v);
	for(;;){
		bands(recvp(jobc));
		sendul(donec, 1);
	}
}

/* one helper for each processor but this one; $NPROC overrides */
static void
helpers(void)
{
	char *s;
	int i, n;

	s = getenv("NPROC");
	n = s != nil ? atoi(s) : sysconf(_SC_NPROCESSORS_ONLN);
	free(s);
	if(n > Maxproc)
		n = Maxproc;
	nhelp = n > 1 ? n-1 : 0;
	jobc = chancreate(sizeof(void*), 0);
	donec = chancreate(sizeof(ulong), 0);
	for(i=0; i<nhelp; i++)
		proccreate(helper, nil, 256*1024);
}

/*
 * Whether the X server reads dst's pixmap: a window's screen image,
 * copied to the window, or a GREY1 image, a stipple for xdraw. Other
 * pixmaps are only ever written (the bits in memory are never behind
 * the server's, see _xgetxdata), so the area drawn need not be put.
 */
int
onx(Memimage *dst)
{
	Xwin *w;

	if(dst->chan == GREY1)
		return 1;
	if(dst->X == nil)
		return 0;
	/* by pixmap: a resize replaces the screen image, not w->screenimage */
	for(w=_x.windows; w!=nil; w=w->next)
		if(((Xmem*)dst->X)->pixmap == w->screenpm || ((Xmem*)dst->X)->pixmap == w->nextscreenpm)
			return 1;
	return 0;
}

/* clipr of the job, shared out */
static void
share(Job *j, Rectangle clipr)
{
	static int started;
	int i, k, n;

	if(!started){
		started = 1;
		helpers();
	}
	n = Dy(clipr)/Minband;
	if(nhelp == 0 || n < 2 || Dx(clipr)*Dy(clipr) < Minarea)
		n = 1;
	if(n > 4*(nhelp+1))
		n = 4*(nhelp+1);
	j->r = clipr;
	j->h = (Dy(clipr)+n-1)/n;
	j->nband = (Dy(clipr)+j->h-1)/j->h;
	k = nhelp < j->nband-1 ? nhelp : j->nband-1;
	for(i=0; i<k; i++)
		sendp(jobc, j);
	bands(j);
	for(i=0; i<k; i++)
		recvul(donec);
}

void
memtridraw(Memtriparam *par, Rectangle clipr, Point zoff)
{
	Job j;

	if(Dx(clipr) <= 0 || Dy(clipr) <= 0)
		return;
	memset(&j, 0, sizeof j);
	j.par = par;
	j.zoff = zoff;
	share(&j, clipr);
	tridone(par->dst, clipr);
}

/* what isn't written directly goes through memimagedraw, not for many procs */
void
memyuvdraw(Memyuvparam *par, Rectangle clipr)
{
	Job j;

	if(Dx(clipr) <= 0 || Dy(clipr) <= 0 || hwyuv(par, clipr))
		return;
	memyuvsync(par, clipr);
	if(_memyuvdirect(par)){
		memset(&j, 0, sizeof j);
		j.video = par;
		share(&j, clipr);
	}else
		_memyuvdraw(par, clipr);
	tridone(par->dst, clipr);
}

/*
 * For gl-tri.c: a window's screen image is drawn by GL in its pixmap,
 * shared through a second connection to the X server (glwindisplay),
 * so that it need not be read back and put. The pixmap of a screen
 * image has every pixel the CPU writes put to it (onx), so it is
 * always as new as the bits in memory, or newer where GL drew.
 */
void	(*glwinfinish)(void);
int	(*glwinheld)(Memimage*);

void*
glwindisplay(void)
{
	static XDisplay *d;

	if(d == nil && _x.display != nil)
		d = XOpenDisplay(DisplayString(_x.display));
	return d;
}

/* a 1×1 pixmap of the screen's depth, to try glbindwin on (glinit) */
uintptr
glwintestbuf(void)
{
	Pixmap p;

	if(_x.display == nil)
		return 0;
	p = XCreatePixmap(_x.display, DefaultRootWindow(_x.display), 1, 1, _x.depth);
	XSync(_x.display, False);
	return p;
}

void
glwinfreebuf(uintptr p)
{
	XFreePixmap(_x.display, p);
	XSync(_x.display, False);
}

uintptr
glwinbuf(Memimage *m)
{
	if(m->X == nil || m->chan == GREY1 || !onx(m))
		return 0;
	return ((Xmem*)m->X)->pixmap;
}

/*
 * The X server has done what was asked of pix, on the GPU too: XSync
 * alone leaves glamor's drawing queued in the server's context, which
 * then lands on top of GL's. Reading a pixel back waits for it.
 */
void
glwinsync(uintptr pix)
{
	XImage *xi;

	xi = XGetImage(_x.display, pix, 0, 0, 1, 1, AllPlanes, ZPixmap);
	if(xi != nil)
		XDestroyImage(xi);
}

/* r of dst was drawn in memory, by memtridraw, memyuvdraw or the GPU */
void
tridone(Memimage *dst, Rectangle r)
{
	if(onx(dst) && rectclip(&r, dst->r)){
		memsync(dst, r, Mread);	/* drawn on the GPU */
		_xputxdata(dst, r);
	}
}
