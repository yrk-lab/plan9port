/*
 * Triangles ('T') and draws on images kept on the GPU, through Metal
 * (mtl-tri.m), and what the platform gives it (mac-screen.m): the
 * device and queue the window is shown through, and which images are
 * a window's.
 */

/* platform */
void*	mtldevice(void);	/* id<MTLDevice>, or nil */
void*	mtlqueue(void);	/* an id<MTLCommandQueue> of it: the window's work goes through it too */
int	mtlwinimg(Memimage*);	/* m is a window's image, shown through mtlwinflush */

/* mtl-tri.m, for the platform */
int	mtlwinflush(Memimage *m, Rectangle r, void *tex);

/* mtl-tri.m, for tests */
typedef struct Mtltest Mtltest;
struct Mtltest
{
	char	renderer[128];
	int	on;	/* hwtriangles draws through Metal */
	int	coverage;	/* 2 exact as memdraw, 1 exactly one on shared edges, 0 neither */
	char	*tier[3];	/* Z16, Z24X8, ZAUTO: "gold", "silver", "bronze", "iron" */
	double	worst[3];	/* worst error / silver bound */
	long	npix[3];
	int	bilinear;	/* the sampler's bilinear against exact: worst channel */
	char	*ctier;	/* its colour tier (Q50) */
	int	cbound;	/* what bilinear colour is held to, as drawn */
	double	gpu;	/* with $devdrawgl's stats: seconds the GPU took so far */
};
extern Mtltest	mtltest;
int	mtlinit(void);
