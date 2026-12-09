/*
 * Triangles ('T') through OpenGL (gl-tri.c), and what each platform
 * gives it: a GL 3.3 core context with glClipControl (gl-egl.c on
 * Linux), and the window system's flush of pixels drawn in memory
 * (tridone, x11-tri.c).
 */

/* platform */
int	glctxinit(char *err, int nerr);	/* 1 if a context was made */
void	glctxacquire(void);	/* current on the calling thread */
void	glctxrelease(void);
extern void	(*glclipcontrol)(GLenum, GLenum);
extern int	glctxes;	/* the context is GLES 2, not GL */
void*	glproc(char*);	/* a GL function, or nil */

/* window system */
void	tridone(Memimage*, Rectangle);
void*	glwindisplay(void);	/* a native display for the context, or nil */
uintptr	glwinbuf(Memimage*);	/* the buffer the window system shows m from, or 0 */
uintptr	glwintestbuf(void);	/* a small buffer of the window system's, or 0 */
void	glwinfreebuf(uintptr);
void	glwinsync(uintptr);	/* the window system's writes so far to the buffer are done */
extern void	(*glwinfinish)(void);	/* set by gl-tri.c: GL's writes done, before the window system reads */
extern int	(*glwinheld)(Memimage*);	/* set by gl-tri.c: GL draws m where the window system shows it */

/* platform: a texture whose pixels are the window system's buffer */
int	glcanbindwin(void);	/* glbindwin may work */
int	glbindwin(uintptr buf, GLuint tex, void **h);
void	glunbindwin(void *h);

/* gl-tri.c, for tests */
typedef struct Gltest Gltest;
struct Gltest
{
	char	renderer[128];
	int	on;	/* hwtriangles draws through GL */
	int	es;	/* GLES 2: the sampler path alone, no ZAUTO; the rest is memdraw's */
	int	coverage;	/* 2 exact as memdraw, 1 exactly one on shared edges, 0 neither */
	char	*tier[3];	/* Z16, Z24X8, ZAUTO: "gold", "silver", "bronze", "iron" */
	double	worst[3];	/* worst error / silver bound */
	long	npix[3];
	int	bilinear;	/* the sampler's bilinear against exact: worst channel */
	char	*ctier;	/* its colour tier (Q50) */
	int	cbound;	/* what bilinear colour is held to, as drawn */
};
extern Gltest	gltest;
int	glinit(void);
