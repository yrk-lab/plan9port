#define Point OSXPoint
#define Rect OSXRect
#import <Metal/Metal.h>
#undef Point
#undef Rect

#include <u.h>
#include <libc.h>
#include <draw.h>
#include <memdraw.h>
#include "mtl-tri.h"

/*
 * Triangles ('T') through Metal, as gl-tri.c does them through
 * OpenGL: images stay on the GPU.
 *
 * An image drawn by 'T' (dst), its depth buffer, and the images it
 * samples (src) get a texture of their own, which outlives the call:
 * a Gimg, hung on the image's Memdata (hw), with the same two dirty
 * rectangles as gl-tri.c's: cpudirty, what the CPU changed since the
 * texture was loaded, and gpudirty, what the GPU changed since it was
 * read back. memdraw calls memsync before it touches pixels; mtlsync
 * then reads back only the rows it needs (glsync's rules), and marks
 * what the CPU is about to change. Before the GPU uses a texture, what
 * the CPU changed is loaded.
 *
 * Every texture is private to the GPU: loads and read backs are
 * blits through shared buffers, all on one queue, the window's, so
 * that the GPU does things in the order they were asked for. Work is
 * put in a command buffer and committed when the CPU must wait for it
 * (a read back), when the window is shown (mtlwinflush), and every so
 * many draws, so that the GPU starts early. Consecutive draws to the
 * same colour and depth textures share a render pass.
 *
 * A window's image is shown from its texture (mtlwinflush): the window
 * system's texture gets a copy on the GPU of what was flushed, after
 * what the CPU changed there is loaded. Nothing is read back for the
 * window, as gl-tri.c does where X's pixmap is GL's (DRI3).
 *
 * The mapping is gl-tri.c's (spec §7.1, Q39), in Metal's terms: clip
 * space positions (x·w, y·w, z·w, w), w = max q/q; c and the
 * texture's u, v as gl-tri.c; window z is Metal's own 0 to 1, clamped
 * (depth clip mode). Metal's window y runs down, as memory does, and
 * its ndc y up: y is negated, and there is no flip. Vertices map to a
 * power-of-2 viewport round the area, as in gl-tri.c, so that they are
 * exact in float: Apple documents no viewport beyond the target, so the
 * start-up test's coverage check is what allows it (the arithmetic
 * study measured it exact on Intel's UHD 617).
 *
 * Depth: Z16 in Depth16Unorm; Z24X8 and ZAUTO in Depth32Float, with
 * the floats last exchanged with the CPU kept (shadow), as gl-tri.c
 * keeps ZAUTO's. Metal has no 24-bit depth on Apple's GPUs, nor on
 * every Intel one: Z24X8 is k·2^-24, exact in float, and its x bits
 * stay in memory. MSL has no double: the GL back end's fp64 depth has
 * no form here, and the tiers are those of fixed-function depth.
 *
 * Refused, so memdraw draws: dst not ARGB32, XRGB32, ABGR32 or XBGR32
 * (RGBA32 is no Metal render format), and the rest gl-tri.c refuses.
 */

extern int memtriexact;	/* libmemdraw/tri.c */
extern void	*objc_autoreleasePoolPush(void);
extern void	objc_autoreleasePoolPop(void*);

Mtltest mtltest;

enum
{
	Vmax	= 16384,	/* largest viewport used: x, y exact in float */
	Nz	= 3,	/* depth formats: Z16, Z24X8, ZAUTO */
	Kgrey	= Nz,	/* Gimg kind: a mask's 8-bit values (GREY1 to GREY8), never drawn on */
	Kconv,	/* Gimg kind: a src in a format Metal has not, as ARGB32, never drawn on */
	Narena	= 4,	/* upload buffers, in turn */
	Arenasz	= 8<<20,
	Ncommit	= 32,	/* encoders a command buffer: then committed */
};

typedef struct Gv Gv;
struct Gv
{
	float	pos[4];	/* clip space, w = max q/q */
	float	c[4];	/* 0..255 */
	float	uv[2];	/* texels, from base */
	int	base[2];	/* whole texels of the triangle's first vertex */
};

typedef struct Gimg Gimg;
struct Gimg
{
	Memdata	*md;
	Rectangle	r;	/* the texture's pixels, as the first image that used it */
	u32int	chan;
	int	width;	/* of the image, words */
	uchar	*addr;	/* byteaddr of r.min */
	int	kind;	/* -1 colour, the depth format 0 to Nz-1, Kgrey or Kconv */
	MTLPixelFormat	pf;
	void	*tex;	/* id<MTLTexture>, retained */
	Rectangle	cpudirty, gpudirty;
	Rectangle	cpuvalid;	/* within gpudirty, read back all the same (mtlsync) */
	float	*shadow;	/* Z24X8, ZAUTO: the depths the CPU and GPU agree on */
	int	xbits;	/* Z24X8: x of the last clear, for depths the shadow does not hold */
	Gimg	*next;
};

#define TEX(g)	((__bridge id<MTLTexture>)(g)->tex)

static int	inited, on;
static id<MTLDevice>	dev;
static id<MTLCommandQueue>	queue;
static id<MTLCommandBuffer>	cb, lastcb;
static id<MTLRenderCommandEncoder>	renc;
static Gimg	*rc, *rz;	/* renc's colour and depth */
static id<MTLBlitCommandEncoder>	benc;
static int	nenc;
static id<MTLTexture>	stex;	/* a src in another format, converted */
static int	sw, sh;
static id<MTLTexture>	dummy;	/* bound where a shader takes no texture */
static int	maxtex, vmax;
static Gimg	*gimgs;
static int	ctxdepth;
static void	*pool;
static int	nowin;	/* $devdrawgl has nowin: read back for the window (for comparing) */
static struct
{
	int	on;	/* $devdrawgl has stats: every 100 'T's, on stderr */
	long	ntri, nload, nread, nwait, nflush;
	vlong	bload, bread;
	vlong	twait;
	long	ncb;
	double	tgpu;	/* seconds the GPU took, summed over command buffers */
} st;

static struct
{
	id<MTLBuffer>	b;
	id<MTLCommandBuffer>	last;	/* the last command buffer that used it */
	int	n;
} arena[Narena];
static int	curarena;

static void	pflush(void);
static int	pending(void);
static int	pendingon(Gimg*);

/*
 * The back end's state is used with drawlk held, so there is no lock
 * here. Taking it makes an autorelease pool (devdraw's threads have
 * none) and draws what lines and polys wait (pflush), so that all else
 * the GPU does comes after them.
 */
static void
acq(void)
{
	if(ctxdepth++ == 0){
		pool = objc_autoreleasePoolPush();
		if(pending())
			pflush();
	}
}

static void
rel(void)
{
	if(--ctxdepth == 0)
		objc_autoreleasePoolPop(pool);
}

static void
endenc(void)
{
	if(renc != nil){
		[renc endEncoding];
		renc = nil;
		rc = rz = nil;
	}
	if(benc != nil){
		[benc endEncoding];
		benc = nil;
	}
}

static id<MTLCommandBuffer>
cmdbuf(void)
{
	if(cb == nil){
		cb = [queue commandBuffer];
		nenc = 0;
	}
	return cb;
}

/* what was asked of the GPU goes to it; wait: and is done */
static void
submit(int wait)
{
	endenc();
	if(cb != nil){
		if(st.on){
			st.ncb++;
			[cb addCompletedHandler:^(id<MTLCommandBuffer> c){
				st.tgpu += c.GPUEndTime - c.GPUStartTime;
				mtltest.gpu += c.GPUEndTime - c.GPUStartTime;
			}];
		}
		[cb commit];
		lastcb = cb;
		arena[curarena].last = cb;
		cb = nil;
	}
	if(wait && lastcb != nil){
		vlong t;

		t = nsec();
		[lastcb waitUntilCompleted];
		st.nwait++;
		st.twait += nsec() - t;
		if([lastcb error] != nil){
			fprint(2, "devdraw: metal: %s: memdraw draws from now on\n",
				[[[lastcb error] localizedDescription] UTF8String]);
			on = mtltest.on = 0;
		}
		lastcb = nil;
	}
}

/* committed now and then, so that the GPU starts early */
static void
maybesubmit(void)
{
	if(cb != nil && nenc >= Ncommit)
		submit(0);
}

static id<MTLRenderCommandEncoder>
render(Gimg *c, Gimg *z)
{
	MTLRenderPassDescriptor *rp;

	if(renc != nil && rc == c && rz == z)
		return renc;
	endenc();
	rp = [MTLRenderPassDescriptor renderPassDescriptor];
	if(c != nil){
		rp.colorAttachments[0].texture = TEX(c);
		rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	}
	if(z != nil){
		rp.depthAttachment.texture = TEX(z);
		rp.depthAttachment.loadAction = MTLLoadActionLoad;
		rp.depthAttachment.storeAction = MTLStoreActionStore;
	}
	renc = [cmdbuf() renderCommandEncoderWithDescriptor:rp];
	[renc setDepthClipMode:MTLDepthClipModeClamp];
	[renc setCullMode:MTLCullModeNone];
	rc = c;
	rz = z;
	nenc++;
	return renc;
}

static id<MTLBlitCommandEncoder>
blit(void)
{
	if(benc != nil)
		return benc;
	endenc();
	benc = [cmdbuf() blitCommandEncoder];
	nenc++;
	return benc;
}

/*
 * The shared buffers the GPU reads uploads from, used in turn: one is
 * used again once the GPU is done with what it last read from it.
 * room makes room for n bytes in the current one, committing what was
 * asked so far when it moves to the next: so it is called before a
 * render encoder is made, never while one is in use.
 */
static int
room(int n)
{
	int i;

	n = (n + 255) & ~255;
	if(arena[curarena].b != nil && arena[curarena].n + n <= Arenasz)
		return 1;
	submit(0);
	i = (curarena + 1) % Narena;
	if(arena[i].last != nil){
		[arena[i].last waitUntilCompleted];
		arena[i].last = nil;
	}
	if(arena[i].b == nil)
		arena[i].b = [dev newBufferWithLength:Arenasz options:MTLResourceStorageModeShared];
	arena[i].n = 0;
	curarena = i;
	return arena[i].b != nil;
}

/* n bytes for the GPU to read, in a shared buffer: *b and *off */
static uchar*
upload(int n, id<MTLBuffer> *b, NSUInteger *off)
{
	n = (n + 255) & ~255;
	if(n > Arenasz){
		*b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
		*off = 0;
		return *b != nil ? [*b contents] : nil;
	}
	if(!room(n))
		return nil;
	*b = arena[curarena].b;
	*off = arena[curarena].n;
	arena[curarena].n += n;
	return (uchar*)[*b contents] + *off;
}

typedef struct Prog Prog;
enum
{
	Pt0,	/* 'T', sampling by hand: + 2·replicated + bilinear */
	Ptsampler	= 4,	/* 'T' through the GPU's sampler */
	Pd,	/* 'd' (hwgen), lines and polys (pflush), fills */
	Pz,	/* depth clears */
	Nprog,
};
static id<MTLFunction>	vfunc[Nprog], ffunc[Nprog];
static int	nosampler;	/* the start-up test's reference */
static int	samplersmooth = 1;	/* bilinear through the sampler: its tier is not iron */
static id<MTLSamplerState>	smp[2][2];	/* [bilinear][replicated] */
static id<MTLDepthStencilState>	dss[8][2];	/* [compare][write] */
static Gv	*gv;
static int	ngv;

/*
 * The vertices are read as 'T' writes them (Gv); fragments get
 * gl-tri.c's varyings, c without perspective and base flat.
 */
static char common[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct Gv { packed_float4 pos; packed_float4 c; packed_float2 uv; packed_int2 base; };\n"
	"struct VO {\n"
	"	float4 pos [[position]];\n"
	"	float4 c [[center_no_perspective]];\n"
	"	float2 uv;\n"
	"	int2 base [[flat]];\n"
	"};\n"
	"vertex VO vs(const device Gv *v [[buffer(0)]], uint id [[vertex_id]]){\n"
	"	VO o;\n"
	"	o.pos = float4(v[id].pos);\n"
	"	o.c = float4(v[id].c);\n"
	"	o.uv = float2(v[id].uv);\n"
	"	o.base = int2(v[id].base);\n"
	"	return o;\n"
	"}\n";

/*
 * gl-tri.c's fragment shader: compiled for REPL (src replicated),
 * SMOOTH (bilinear) and SAMPLER, so that each does only what it needs.
 * Out-of-bounds reads are undefined in Metal: every read is tested.
 */
static char tfs[] =
	"struct Tu { packed_int4 clip, sr, tr; packed_int2 sp; packed_float2 tsize; int zdiscard, noalpha; };\n"
	"static int wrap(int a, int n){\n"
	"	int r = a % n;\n"
	"	return r < 0 ? r + n : r;\n"
	"}\n"
	"static int2 wrap2(int2 p, int4 sr){\n"
	"#if REPL\n"
	"	return sr.xy + int2(wrap(p.x - sr.x, sr.z - sr.x), wrap(p.y - sr.y, sr.w - sr.y));\n"
	"#else\n"
	"	return p;\n"
	"#endif\n"
	"}\n"
	/* p after clipr and replication */
	"static float4 fetch(texture2d<float> tex, int2 p, int4 tr, int noalpha){\n"
	"	if(p.x < tr.x || p.y < tr.y || p.x >= tr.z || p.y >= tr.w) return float4(0.0);\n"
	"	float4 s = round(tex.read(uint2(p - tr.xy)) * 255.0);\n"
	"	if(noalpha) s.a = 255.0;\n"
	"	return s;\n"
	"}\n"
	"fragment float4 fs(VO in [[stage_in]], constant Tu &u [[buffer(0)]],\n"
	"	texture2d<float> tex [[texture(0)]], sampler smp [[sampler(0)]]){\n"
	"	float4 s;\n"
	"	int4 clip = int4(u.clip), sr = int4(u.sr), tr = int4(u.tr);\n"
	"	int2 sp = int2(u.sp);\n"
	"#if SAMPLER\n"
	"	s = round(tex.sample(smp, (float2(in.base) + in.uv) / float2(u.tsize)) * 255.0);\n"
	"	if(u.noalpha) s.a = 255.0;\n"
	"#elif SMOOTH\n"
	"	float2 a = in.uv - 0.5, f = floor(a), g = a - f;\n"
	"	int2 p = in.base + int2(f) + sp, q = p + 1;\n"
	"	int2 wp = wrap2(p, sr), wq = wp + 1;\n"
	"#if REPL\n"
	"	if(wq.x >= sr.z) wq.x = sr.x;\n"
	"	if(wq.y >= sr.w) wq.y = sr.y;\n"
	"#endif\n"
	"	bool x0 = p.x >= clip.x && p.x < clip.z, x1 = q.x >= clip.x && q.x < clip.z;\n"
	"	bool y0 = p.y >= clip.y && p.y < clip.w, y1 = q.y >= clip.y && q.y < clip.w;\n"
	"	float4 s0 = x0 && y0 ? fetch(tex, wp, tr, u.noalpha) : float4(0.0);\n"
	"	float4 s1 = x1 && y0 ? fetch(tex, int2(wq.x, wp.y), tr, u.noalpha) : float4(0.0);\n"
	"	float4 s2 = x0 && y1 ? fetch(tex, int2(wp.x, wq.y), tr, u.noalpha) : float4(0.0);\n"
	"	float4 s3 = x1 && y1 ? fetch(tex, wq, tr, u.noalpha) : float4(0.0);\n"
	"	s = floor(mix(mix(s0, s1, g.x), mix(s2, s3, g.x), g.y) + 0.5);\n"
	"#else\n"
	"	int2 p = in.base + int2(floor(in.uv)) + sp;\n"
	"	if(p.x < clip.x || p.y < clip.y || p.x >= clip.z || p.y >= clip.w) s = float4(0.0);\n"
	"	else s = fetch(tex, wrap2(p, sr), tr, u.noalpha);\n"
	"#endif\n"
	"	uint4 c = uint4(clamp(floor(in.c + 0.5), 0.0, 255.0));\n"
	"	uint4 t = uint4(s)*c + 128u;\n"	/* CALC11 */
	"	t = (t + (t >> 8u)) >> 8u;\n"
	"	if(u.zdiscard != 0 && all(t == uint4(0u))) discard_fragment();\n"
	"	return float4(t) / 255.0;\n"
	"}\n";

/*
 * 'd' on the GPU (hwgen): gl-tri.c's, memdraw's arithmetic for every
 * op, exactly (CALC11 and CALC12 in float, exact below 2^24), on src,
 * mask and a copy of dst's pixels (dtex). Values 0..255; positions in
 * image coordinates, the pixel's top left. Reads by integer position,
 * clamped as gl-tri.c's CLAMP_TO_EDGE.
 */
static char dfs[] =
	"struct Du {\n"
	"	packed_float4 scol, sr, mr;\n"
	"	packed_float2 dmin, sdelta, sorg, ssize, mdelta, morg, msize, dorg, dsize;\n"
	"	float op, smode, srepl, salpha, mmode, mrepl, mval, dread, dalpha;\n"
	"};\n"
	"static float wrap(float a, float n){\n"
	"	float r = a - n*floor(a/n);\n"
	"	if(r < 0.0) r += n; else if(r >= n) r -= n;\n"
	"	return r;\n"
	"}\n"
	"static float2 wrap2(float2 q, float4 r){ return r.xy + float2(wrap(q.x - r.x, r.z - r.x), wrap(q.y - r.y, r.w - r.y)); }\n"
	"static float4 fetch(texture2d<float> t, float2 q, float2 org, float2 size){\n"
	"	float2 p = clamp(q - org, float2(0.0), size - 1.0);\n"
	"	return floor(t.read(uint2(p)) * 255.0 + 0.5);\n"
	"}\n"
	"static float c11(float a, float v){ float t = a*v + 128.0; return floor((t + floor(t/256.0))/256.0); }\n"
	"static float4 c11v(float a, float4 v){ float4 t = a*v + 128.0; return floor((t + floor(t/256.0))/256.0); }\n"
	"static float4 c12v(float a1, float4 v1, float a2, float4 v2){ float4 t = a1*v1 + a2*v2 + 128.0; return floor((t + floor(t/256.0))/256.0); }\n"
	"fragment float4 dfs(VO in [[stage_in]], constant Du &u [[buffer(0)]],\n"
	"	texture2d<float> stex [[texture(0)]], texture2d<float> mtex [[texture(1)]], texture2d<float> dtex [[texture(2)]]){\n"
	"	float2 p = floor(in.pos.xy) + float2(u.dmin);\n"
	"	float4 s, d, o;\n"
	"	float ma, sa, da, fs, fd, op = u.op;\n"
	"	if(u.smode < 0.5) s = float4(u.scol);\n"
	"	else{\n"
	"		float2 q = p + float2(u.sdelta);\n"
	"		if(u.srepl > 0.5) q = wrap2(q, float4(u.sr));\n"
	"		s = fetch(stex, q, float2(u.sorg), float2(u.ssize));\n"
	"		if(u.salpha < 0.5) s.a = 255.0;\n"
	"	}\n"
	"	if(u.mmode < 0.5) ma = u.mval;\n"
	"	else{\n"
	"		float2 q = p + float2(u.mdelta);\n"
	"		if(u.mrepl > 0.5) q = wrap2(q, float4(u.mr));\n"
	"		float4 m = fetch(mtex, q, float2(u.morg), float2(u.msize));\n"
	"		ma = u.mmode < 1.5 ? m.a : m.r;\n"
	"	}\n"
	"	d = u.dread > 0.5 ? fetch(dtex, p, float2(u.dorg), float2(u.dsize)) : float4(0.0);\n"
	"	sa = s.a;\n"
	"	da = u.dalpha > 0.5 ? d.a : 255.0;\n"
	"	d.a = da;\n"
	"	if(op < 0.5)\n"	/* Clear */
	"		o = float4(0.0);\n"
	"	else if(op == 1.0 || op == 4.0){\n"	/* DoutS, DinS */
	"		fd = c11(sa, ma);\n"
	"		if(op == 1.0) fd = 255.0 - fd;\n"
	"		o = c11v(fd, d);\n"
	"	}else if(op == 2.0 || op == 8.0 || op == 10.0){\n"	/* SoutD, SinD, S */
	"		if(op == 2.0) da = 255.0 - da;\n"
	"		fs = ma;\n"
	"		if(op != 10.0) fs = c11(fs, da);\n"
	"		o = c11v(fs, s);\n"
	"	}else if(op == 11.0){\n"	/* SoverD */
	"		fd = 255.0 - c11(sa, ma);\n"
	"		o = c12v(ma, s, fd, d);\n"
	"	}else{\n"	/* SxorD, DatopS, DoverS, SatopD */
	"		fs = op == 9.0 ? c11(ma, da) : c11(ma, 255.0 - da);\n"
	"		if(op == 7.0) fd = 255.0;\n"
	"		else{\n"
	"			fd = c11(sa, ma);\n"
	"			if(op != 6.0) fd = 255.0 - fd;\n"
	"		}\n"
	"		o = c12v(fs, s, fd, d);\n"
	"	}\n"
	/* as memdraw stores bytes: colour over alpha (not premultiplied) wraps; x is 0 */
	"	o -= 256.0*floor(o / 256.0);\n"
	"	if(u.dalpha < 0.5) o.a = 0.0;\n"
	"	return o / 255.0;\n"
	"}\n";

/*
 * Depth clears: a value written as the arithmetic study wrote exact
 * depths, so that the hardware's conversion keeps it: Z16 as
 * (k + 1/4)/65535; Depth32Float as the float itself.
 */
static char zfs[] =
	"struct ZO { float d [[depth(any)]]; };\n"
	"fragment ZO zfs(VO in [[stage_in]], constant float &z [[buffer(0)]]){\n"
	"	ZO o;\n"
	"	o.d = z;\n"
	"	return o;\n"
	"}\n";

typedef struct Du Du;
struct Du
{
	float	scol[4], sr[4], mr[4];
	float	dmin[2], sdelta[2], sorg[2], ssize[2], mdelta[2], morg[2], msize[2], dorg[2], dsize[2];
	float	op, smode, srepl, salpha, mmode, mrepl, mval, dread, dalpha;
};

typedef struct Tu Tu;
struct Tu
{
	int	clip[4], sr[4], tr[4];
	int	sp[2];
	float	tsize[2];
	int	zdiscard, noalpha;
};

static int	nohwgen;	/* hwgen failed: memdraw draws 'd' */
static id<MTLTexture>	dcopy[2];	/* dst's pixels for the shader: [RGBA8, else BGRA8] */
/*
 * Smaller 'd's are left to memdraw, on the rows mtlsync reads back:
 * each costs a pass and a copy of dst's pixels. $devdrawglmin sets it
 * (0: every 'd').
 */
static int	hwgenmin = 64*64;
static int	hwgen(Memdrawparam*, Gimg*);

/* how a Memimage's pixels go to and from Metal: 32 bits, 8-bit channels, in memory order */
static int
pixfmt(u32int chan, MTLPixelFormat *f, int *alpha)
{
	switch(chan){
	case ARGB32:
	case XRGB32:
		*f = MTLPixelFormatBGRA8Unorm;
		*alpha = chan == ARGB32;
		return 1;
	case ABGR32:
	case XBGR32:
		*f = MTLPixelFormatRGBA8Unorm;
		*alpha = chan == ABGR32;
		return 1;
	}
	return 0;
}

/* a mask's formats, held as Kgrey */
static int
isgrey(u32int chan)
{
	return chan == GREY1 || chan == GREY2 || chan == GREY4 || chan == GREY8;
}

static MTLPixelFormat
zpf(int kind)
{
	return kind == 0 ? MTLPixelFormatDepth16Unorm : MTLPixelFormatDepth32Float;
}

static int
zindex(u32int chan)
{
	switch(chan){
	case Z16:
		return 0;
	case Z24X8:
		return 1;
	case ZAUTO:
		return 2;
	}
	return -1;
}

/* a render pipeline: prog's shaders to colour format cf (or none) and depth zf (or none), blending as op */
typedef struct Pipe Pipe;
struct Pipe
{
	int	prog;
	MTLPixelFormat	cf, zf;
	int	op;	/* -1: no blending */
	int	alpha;	/* alpha written */
	void	*ps;
};
static Pipe	*pipes;
static int	npipe;

static void
setblend(MTLRenderPipelineColorAttachmentDescriptor *a, int op, int alpha)
{
	MTLBlendFactor s, d;

	/* Porter–Duff on premultiplied alpha, as memdraw composites (Q18) */
	switch(op){
	default:
	case Clear:	s = MTLBlendFactorZero; d = MTLBlendFactorZero; break;
	case DoutS:	s = MTLBlendFactorZero; d = MTLBlendFactorOneMinusSourceAlpha; break;
	case SoutD:	s = MTLBlendFactorOneMinusDestinationAlpha; d = MTLBlendFactorZero; break;
	case SxorD:	s = MTLBlendFactorOneMinusDestinationAlpha; d = MTLBlendFactorOneMinusSourceAlpha; break;
	case DinS:	s = MTLBlendFactorZero; d = MTLBlendFactorSourceAlpha; break;
	case D:	s = MTLBlendFactorZero; d = MTLBlendFactorOne; break;
	case DatopS:	s = MTLBlendFactorOneMinusDestinationAlpha; d = MTLBlendFactorSourceAlpha; break;
	case DoverS:	s = MTLBlendFactorOneMinusDestinationAlpha; d = MTLBlendFactorOne; break;
	case SinD:	s = MTLBlendFactorDestinationAlpha; d = MTLBlendFactorZero; break;
	case SatopD:	s = MTLBlendFactorDestinationAlpha; d = MTLBlendFactorOneMinusSourceAlpha; break;
	case S:	s = MTLBlendFactorOne; d = MTLBlendFactorZero; break;
	case SoverD:	s = MTLBlendFactorOne; d = MTLBlendFactorOneMinusSourceAlpha; break;
	}
	if(!alpha){
		/* no alpha channel: alpha is 255 */
		if(s == MTLBlendFactorDestinationAlpha)
			s = MTLBlendFactorOne;
		else if(s == MTLBlendFactorOneMinusDestinationAlpha)
			s = MTLBlendFactorZero;
	}
	a.blendingEnabled = YES;
	a.rgbBlendOperation = MTLBlendOperationAdd;
	a.alphaBlendOperation = MTLBlendOperationAdd;
	a.sourceRGBBlendFactor = s;
	a.sourceAlphaBlendFactor = s;
	a.destinationRGBBlendFactor = d;
	a.destinationAlphaBlendFactor = d;
}

static id<MTLRenderPipelineState>
getpipe(int prog, MTLPixelFormat cf, MTLPixelFormat zf, int op, int alpha)
{
	MTLRenderPipelineDescriptor *pd;
	id<MTLRenderPipelineState> ps;
	NSError *err;
	Pipe *p;
	int i;

	for(i=0; i<npipe; i++){
		p = &pipes[i];
		if(p->prog == prog && p->cf == cf && p->zf == zf && p->op == op && p->alpha == alpha)
			return (__bridge id<MTLRenderPipelineState>)p->ps;
	}
	pd = [MTLRenderPipelineDescriptor new];
	pd.vertexFunction = vfunc[prog];
	pd.fragmentFunction = ffunc[prog];
	if(cf != MTLPixelFormatInvalid){
		pd.colorAttachments[0].pixelFormat = cf;
		pd.colorAttachments[0].writeMask = alpha ? MTLColorWriteMaskAll
			: MTLColorWriteMaskRed|MTLColorWriteMaskGreen|MTLColorWriteMaskBlue;
		if(op >= 0)
			setblend(pd.colorAttachments[0], op, alpha);
	}
	pd.depthAttachmentPixelFormat = zf;
	err = nil;
	ps = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
	if(ps == nil){
		fprint(2, "devdraw: metal pipeline: %s\n", err != nil ? [[err description] UTF8String] : "failed");
		return nil;
	}
	p = realloc(pipes, (npipe+1)*sizeof pipes[0]);
	if(p == nil)
		return ps;
	pipes = p;
	p = &pipes[npipe++];
	p->prog = prog;
	p->cf = cf;
	p->zf = zf;
	p->op = op;
	p->alpha = alpha;
	p->ps = (__bridge_retained void*)ps;
	return ps;
}

static id<MTLTexture>
newtex(MTLPixelFormat f, int w, int h, int target)
{
	MTLTextureDescriptor *td;

	td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead | (target ? MTLTextureUsageRenderTarget : 0);
	/*
	 * PixelFormatView turns off the lossless compression some GPUs
	 * give render targets: on Intel its resolves cost more than the
	 * draws (a frame of fill, depth clear, 'T' and copy at 1920×1144
	 * took 60 ms with it, 9 without).
	 */
	td.usage |= MTLTextureUsagePixelFormatView;
	td.storageMode = MTLStorageModePrivate;
	return [dev newTextureWithDescriptor:td];
}

static int
rup(int n)
{
	return (n + 255) & ~255;
}

static Rectangle
runion(Rectangle a, Rectangle b)
{
	if(Dx(a) <= 0 || Dy(a) <= 0)
		return b;
	if(Dx(b) <= 0 || Dy(b) <= 0)
		return a;
	combinerect(&a, b);
	return a;
}

static int
rempty(Rectangle r)
{
	return Dx(r) <= 0 || Dy(r) <= 0;
}

/* m's pixels are laid out as g's: the same data seen through the same rectangle */
static int
samelayout(Gimg *g, Memimage *m)
{
	return m->chan == g->chan && m->width == g->width && rectinrect(m->r, g->r)
		&& byteaddr(m, g->r.min) == g->addr;
}

static Gimg*
gimg(Memimage *m, int kind)
{
	Gimg *g;
	id<MTLTexture> t;
	MTLPixelFormat f;
	int a;

	g = m->data->hw;
	if(g != nil)
		return samelayout(g, m) ? g : nil;
	if(Dx(m->r) > maxtex || Dy(m->r) > maxtex || rempty(m->r))
		return nil;
	f = MTLPixelFormatInvalid;
	if(kind < 0 && !pixfmt(m->chan, &f, &a))
		return nil;
	if(kind == Kgrey && !isgrey(m->chan) || kind == Kconv && (isgrey(m->chan) || zindex(m->chan) >= 0 || pixfmt(m->chan, &f, &a)))
		return nil;
	g = mallocz(sizeof *g, 1);
	if(g == nil)
		return nil;
	g->md = m->data;
	g->r = m->r;
	g->chan = m->chan;
	g->width = m->width;
	g->addr = byteaddr(m, m->r.min);
	g->kind = kind;
	switch(kind){
	case -1:
		break;
	case 0:
	case 1:
	case 2:
		f = zpf(kind);
		if(kind > 0){
			g->shadow = malloc(Dx(m->r)*Dy(m->r)*sizeof(float));
			if(g->shadow == nil){
				free(g);
				return nil;
			}
		}
		break;
	case Kgrey:
		/* sampled, never drawn on */
		f = MTLPixelFormatR8Unorm;
		break;
	case Kconv:
		f = MTLPixelFormatBGRA8Unorm;
		break;
	}
	g->pf = f;
	t = newtex(f, Dx(m->r), Dy(m->r), kind < Nz);
	if(t == nil){
		fprint(2, "devdraw: metal: no texture for %R\n", m->r);
		free(g->shadow);
		free(g);
		return nil;
	}
	g->tex = (__bridge_retained void*)t;
	g->cpudirty = g->r;	/* nothing loaded yet */
	g->next = gimgs;
	gimgs = g;
	m->data->hw = g;
	return g;
}

static uchar*
gaddr(Gimg *g, Point p)
{
	return g->addr + (p.y - g->r.min.y)*g->width*sizeof(u32int)
		+ (p.x - g->r.min.x)*(g->kind == 0 ? 2 : 4);
}

static void
copytotex(Gimg *g, Rectangle r, id<MTLBuffer> b, NSUInteger off, int bpr)
{
	[blit() copyFromBuffer:b sourceOffset:off sourceBytesPerRow:bpr sourceBytesPerImage:bpr*Dy(r)
		sourceSize:MTLSizeMake(Dx(r), Dy(r), 1)
		toTexture:TEX(g) destinationSlice:0 destinationLevel:0
		destinationOrigin:MTLOriginMake(r.min.x - g->r.min.x, r.min.y - g->r.min.y, 0)];
}

/* load r of the CPU's pixels into g's texture */
static void
load(Gimg *g, Rectangle r)
{
	id<MTLBuffer> b;
	NSUInteger off;
	uchar *p, *row, *q;
	float *fp, *sp;
	u32int *zp;
	Memimage *v;
	u32int c;
	int x, y, n, bpp, d, sh, k;

	if(!rectclip(&r, g->r))
		return;
	bpp = g->kind == Kgrey ? 1 : g->kind == 0 ? 2 : 4;
	n = bpp*Dx(r);
	/*
	 * Kconv: memdraw's values, from a view of g's pixels; not by
	 * memimagedraw, which a 'd' on the GPU may be inside of: its
	 * parameters are static.
	 */
	v = nil;
	if(g->kind == Kconv && (v = allocmemimaged(g->r, g->chan, g->md, nil)) == nil)
		return;
	if((p = upload(n*Dy(r), &b, &off)) == nil){
		free(v);
		return;
	}
	switch(g->kind){
	case -1:
	case 0:
		for(y=r.min.y; y<r.max.y; y++)
			memmove(p + (y - r.min.y)*n, gaddr(g, Pt(r.min.x, y)), n);
		break;
	case 1:
	case 2:
		fp = (float*)p;
		for(y=r.min.y; y<r.max.y; y++){
			zp = (u32int*)gaddr(g, Pt(r.min.x, y));
			sp = g->shadow + (y - g->r.min.y)*Dx(g->r) + (r.min.x - g->r.min.x);
			for(x=0; x<Dx(r); x++)
				*fp++ = sp[x] = g->kind == 1 ? (zp[x] >> 8) * (1.0/16777216.0) : zp[x] * (1.0/4294967296.0);
		}
		break;
	case Kgrey:
		/* GREY1 to GREY8 to the 8-bit values memdraw's masks give */
		d = chantodepth(g->chan);
		q = p;
		for(y=r.min.y; y<r.max.y; y++){
			row = g->addr + (y - g->r.min.y)*g->width*sizeof(u32int);
			for(x=r.min.x; x<r.max.x; x++){
				k = (x - g->r.min.x) + ((g->r.min.x*d) & 7)/d;	/* pixels from row's first byte */
				c = row[k*d/8];
				sh = 8 - d - (k*d & 7);
				c = (c >> sh) & ((1<<d) - 1);
				*q++ = d == 8 ? c : c*255/((1<<d) - 1);
			}
		}
		break;
	case Kconv:
		/* as ARGB32: B, G, R, A */
		q = p;
		for(y=r.min.y; y<r.max.y; y++)
		for(x=r.min.x; x<r.max.x; x++){
			c = _imgtorgba(v, _pixelbits(v, Pt(x, y)));
			*q++ = c>>8;
			*q++ = c>>16;
			*q++ = c>>24;
			*q++ = c;
		}
		free(v);
		break;
	}
	copytotex(g, r, b, off, n);
	st.nload++;
	st.bload += n*Dy(r);
}

/* read r of g's texture back into the CPU's pixels */
static void
readback(Gimg *g, Rectangle r)
{
	id<MTLBuffer> b;
	uchar *p;
	float *fp, *sp;
	u32int *zp;
	double d;
	int x, y, n, bpp;
	u32int k;

	if(!rectclip(&r, g->r))
		return;
	bpp = g->kind == 0 ? 2 : 4;
	n = bpp*Dx(r);
	b = [dev newBufferWithLength:n*Dy(r) options:MTLResourceStorageModeShared];
	if(b == nil)
		return;
	[blit() copyFromTexture:TEX(g) sourceSlice:0 sourceLevel:0
		sourceOrigin:MTLOriginMake(r.min.x - g->r.min.x, r.min.y - g->r.min.y, 0)
		sourceSize:MTLSizeMake(Dx(r), Dy(r), 1)
		toBuffer:b destinationOffset:0 destinationBytesPerRow:n destinationBytesPerImage:n*Dy(r)];
	submit(1);
	st.nread++;
	st.bread += n*Dy(r);
	p = [b contents];
	switch(g->kind){
	case -1:
	case 0:
		for(y=r.min.y; y<r.max.y; y++)
			memmove(gaddr(g, Pt(r.min.x, y)), p + (y - r.min.y)*n, n);
		break;
	case 1:
	case 2:
		/* only depths that changed: float keeps 24 of the 32 bits */
		fp = (float*)p;
		for(y=r.min.y; y<r.max.y; y++){
			zp = (u32int*)gaddr(g, Pt(r.min.x, y));
			sp = g->shadow + (y - g->r.min.y)*Dx(g->r) + (r.min.x - g->r.min.x);
			for(x=0; x<Dx(r); x++, fp++){
				if(*fp == sp[x])
					continue;
				if(g->kind == 1){
					d = *fp * 16777216.0;
					k = d >= 16777215.0 ? 0xFFFFFF : d <= 0 ? 0 : (u32int)d;
					zp[x] = k<<8 | (sp[x] < 0 ? g->xbits : zp[x] & 0xFF);
				}else{
					d = *fp * 4294967296.0;
					zp[x] = d >= 4294967295.0 ? 0xFFFFFFFF : d <= 0 ? 0 : (u32int)d;
				}
				sp[x] = *fp;
			}
		}
		break;
	}
}

/* the texture up to date, for the GPU */
static void
gpuready(Gimg *g)
{
	if(!rempty(g->cpudirty)){
		load(g, g->cpudirty);
		g->cpudirty = Rect(0, 0, 0, 0);
	}
}

/* the GPU changed r of g */
static void
gpuwrote(Gimg *g, Rectangle r)
{
	g->gpudirty = runion(g->gpudirty, r);
	if(rectXrect(g->cpuvalid, r))
		g->cpuvalid = Rect(0, 0, 0, 0);
}

/* the CPU's copy of s is not current: the GPU changed it since */
static int
stale(Gimg *g, Rectangle s)
{
	return rectclip(&s, g->gpudirty) && !rectinrect(s, g->cpuvalid);
}

/*
 * memsynchook: memdraw is about to read, change or overwrite r of m.
 * glsync's rules: only the rows of r come back, in a band that grows.
 */
static void
mtlsync(Memimage *m, Rectangle r, int mode)
{
	Gimg *g;

	g = m->data->hw;
	if(pendingon(g)){
		acq();	/* the lines and polys waiting are drawn first */
		rel();
	}
	if(!samelayout(g, m) || !rectclip(&r, g->r))
		r = g->r;	/* another view of the pixels: all of them */
	if(mode == Mover && rectinrect(g->gpudirty, r))
		g->gpudirty = g->cpuvalid = Rect(0, 0, 0, 0);
	else if(!rempty(g->gpudirty)){
		Rectangle b, u;

		/*
		 * What the CPU changed (cpudirty, a bounding box) must stay
		 * inside the current pixels, and is loaded before any read
		 * back, which would undo it.
		 */
		u = mode != Mread ? runion(g->cpudirty, r) : r;
		if(!stale(g, r) && stale(g, u)){
			acq();
			gpuready(g);
			rel();
		}else if(stale(g, r)){
			/*
			 * cpuvalid grows to a band of whole rows taking in r's,
			 * reading back only the rows it gains.
			 */
			Rectangle v;

			v = g->cpuvalid;
			if(rempty(v) || v.min.x != g->r.min.x || v.max.x != g->r.max.x){
				v = Rect(0, 0, 0, 0);
				b = Rect(g->r.min.x, r.min.y, g->r.max.x, r.max.y);
			}else{
				int n;

				/* at least doubled, toward r: a few read backs a frame */
				b = runion(v, Rect(g->r.min.x, r.min.y, g->r.max.x, r.max.y));
				n = 2*Dy(v) - Dy(b);
				if(n > 0){
					if(r.min.y < v.min.y)
						b.min.y -= n;
					else
						b.max.y += n;
					if(b.min.y < g->r.min.y)
						b.min.y = g->r.min.y;
					if(b.max.y > g->r.max.y)
						b.max.y = g->r.max.y;
				}
			}
			acq();
			if(!rempty(g->cpudirty) && (rempty(v) || !rectinrect(g->cpudirty, v))){
				gpuready(g);
				v = Rect(0, 0, 0, 0);	/* nothing kept: read all of b */
			}
			if(rempty(v)){
				u = b;
				if(rectclip(&u, g->gpudirty))
					readback(g, u);
			}else{
				u = Rect(b.min.x, b.min.y, b.max.x, v.min.y);
				if(rectclip(&u, g->gpudirty))
					readback(g, u);
				u = Rect(b.min.x, v.max.y, b.max.x, b.max.y);
				if(rectclip(&u, g->gpudirty))
					readback(g, u);
			}
			if(rectinrect(g->gpudirty, b))
				g->gpudirty = g->cpuvalid = Rect(0, 0, 0, 0);
			else
				g->cpuvalid = b;
			rel();
		}
	}
	if(mode != Mread)
		g->cpudirty = runion(g->cpudirty, r);
}

static void
dropgimg(Gimg *g)
{
	Gimg **l;

	if(rc == g || rz == g)
		endenc();
	/* the command buffers that use the texture keep it */
	CFRelease(g->tex);
	for(l=&gimgs; *l!=nil; l=&(*l)->next)
		if(*l == g){
			*l = g->next;
			break;
		}
	free(g->shadow);
	free(g);
}

/* memfreehook: the pixels are going */
static void
mtlfree(Memdata *md)
{
	acq();
	dropgimg(md->hw);
	rel();
	md->hw = nil;
}

/*
 * Vertices for the GPU: gl-tri.c's Vmap, from the texture's origin; y
 * negated into Metal's ndc.
 */
typedef struct Vmap Vmap;
struct Vmap
{
	vlong	ox, oy;	/* the texture's origin, 28.4 */
	Rectangle	clip;	/* the area and a pixel round it, from the origin */
	int	vx, vy, v;	/* viewport */
	int	fast;	/* src through the sampler (§5.3): bases from src->r.min */
	int	repl;	/* and wrapped into it */
	int	bx, by;	/* sp - src->r.min */
	int	tw, th;	/* Dx, Dy of src->r */
};

static void
emit(Vmap *m, Gv *g, double x, double y, double z, double c[4],
	double q, double u, double v, int bu, int bv)
{
	double w, nx, ny;
	int i;

	w = 1/q;
	nx = (x/16 - m->vx)*2/m->v - 1;
	ny = 1 - (y/16 - m->vy)*2/m->v;
	g->pos[0] = nx*w;
	g->pos[1] = ny*w;
	g->pos[2] = z/4294967296.0*w;
	g->pos[3] = w;
	for(i=0; i<4; i++)
		g->c[i] = c[i];
	g->uv[0] = u;
	g->uv[1] = v;
	g->base[0] = bu;
	g->base[1] = bv;
}

typedef struct Pt2 Pt2;
struct Pt2
{
	long double	x, y;
};

static int
cliphalf(Pt2 *in, int n, Pt2 *out, int axis, long double lim, int keepless)
{
	Pt2 a, b, p;
	long double ac, bc, t;
	int i, m, ain, bin;

	m = 0;
	for(i=0; i<n; i++){
		a = in[i];
		b = in[(i+1)%n];
		ac = axis ? a.y : a.x;
		bc = axis ? b.y : b.x;
		ain = keepless ? ac <= lim : ac >= lim;
		bin = keepless ? bc <= lim : bc >= lim;
		if(ain)
			out[m++] = a;
		if(ain != bin){
			t = (lim - ac)/(bc - ac);
			if(axis){
				p.y = lim;
				p.x = a.x + (b.x - a.x)*t;
			}else{
				p.x = lim;
				p.y = a.y + (b.y - a.y)*t;
			}
			/* to the GPU's 1/256 pixel grid */
			p.x = roundl(p.x*16)/16;
			p.y = roundl(p.y*16)/16;
			out[m++] = p;
		}
	}
	return m;
}

/* one triangle into g; returns the number of vertices (gl-tri.c's tri) */
static int
tri(Vmap *m, Vertex *v, u32int mode, Gv *g)
{
	vlong x[3], y[3], o, cx, cy, lim;
	double c[3][4], q[3], u[3], vv[3], dc[4];
	long double lam[3], A, lc[4], lq, lu, lv, lz;
	Pt2 a[16], b[16];
	u32int qmax;
	int i, j, k, n, bu, bv, front, cull, inside;
	vlong eu, ev;

	o = ((vlong)v[1].xy.x - v[0].xy.x)*((vlong)v[2].xy.y - v[0].xy.y)
		- ((vlong)v[1].xy.y - v[0].xy.y)*((vlong)v[2].xy.x - v[0].xy.x);
	if(o == 0)
		return 0;
	front = (mode&Tcw) ? o > 0 : o < 0;
	cull = mode&Cullmask;
	if((cull == Noback && !front) || (cull == Nofront && front))
		return 0;

	qmax = v[0].q;
	if(v[1].q > qmax)
		qmax = v[1].q;
	if(v[2].q > qmax)
		qmax = v[2].q;
	bu = v[0].uv.x >> 16;
	bv = v[0].uv.y >> 16;
	eu = bu;
	ev = bv;
	if(m->fast){
		/* the texel base in the texture, wrapped: float keeps its fraction */
		eu += m->bx;
		ev += m->by;
		if(m->repl){
			eu = (eu % m->tw + m->tw) % m->tw;
			ev = (ev % m->th + m->th) % m->th;
		}
	}
	cx = 16*(vlong)(m->vx + m->v/2);
	cy = 16*(vlong)(m->vy + m->v/2);
	lim = 16*(vlong)(m->v/2 - 1);
	inside = 1;
	for(i=0; i<3; i++){
		x[i] = v[i].xy.x - m->ox;
		y[i] = v[i].xy.y - m->oy;
		if(x[i] - cx < -lim || x[i] - cx > lim || y[i] - cy < -lim || y[i] - cy > lim)
			inside = 0;
		for(j=0; j<4; j++)
			c[i][j] = v[i].c >> (24-8*j) & 0xFF;
		q[i] = (double)v[i].q / qmax;
		u[i] = ((vlong)v[i].uv.x - ((vlong)bu<<16)) / 65536.0;
		vv[i] = ((vlong)v[i].uv.y - ((vlong)bv<<16)) / 65536.0;
	}
	if(inside){
		for(i=0; i<3; i++)
			emit(m, &g[i], x[i], y[i], v[i].z, c[i], q[i], u[i], vv[i], eu, ev);
		return 3;
	}

	/* clip to the area and a pixel round it (§7.3) */
	for(i=0; i<3; i++){
		a[i].x = x[i];
		a[i].y = y[i];
	}
	n = cliphalf(a, 3, b, 0, 16*m->clip.min.x, 0);
	n = cliphalf(b, n, a, 0, 16*m->clip.max.x, 1);
	n = cliphalf(a, n, b, 1, 16*m->clip.min.y, 0);
	n = cliphalf(b, n, a, 1, 16*m->clip.max.y, 1);
	if(n < 3)
		return 0;
	A = o;
	for(j=0; j<n; j++){
		/* the new vertex's attributes, from its exact barycentrics; all linear on the screen */
		for(i=0; i<3; i++){
			int p, r;

			p = (i+1)%3;
			r = (i+2)%3;
			lam[i] = ((long double)(x[r] - x[p])*(a[j].y - y[p])
				- (long double)(y[r] - y[p])*(a[j].x - x[p])) / A;
		}
		lz = lq = lu = lv = 0;
		lc[0] = lc[1] = lc[2] = lc[3] = 0;
		for(i=0; i<3; i++){
			lz += lam[i]*v[i].z;
			lq += lam[i]*q[i];
			lu += lam[i]*q[i]*u[i];
			lv += lam[i]*q[i]*vv[i];
			for(k=0; k<4; k++)
				lc[k] += lam[i]*c[i][k];
		}
		for(k=0; k<4; k++)
			dc[k] = lc[k];
		emit(m, &g[3*n+j], a[j].x, a[j].y, lz, dc, lq, lu/lq, lv/lq, eu, ev);
	}
	/* a fan, as a list; the polygon's vertices were put after the 3(n-2) used */
	k = 0;
	for(j=1; j+1<n; j++){
		g[k++] = g[3*n];
		g[k++] = g[3*n+j];
		g[k++] = g[3*n+j+1];
	}
	return k;
}

/* the most vertices tri can write, scratch included */
enum
{
	Maxpoly	= 9,
	Maxgv	= 4*Maxpoly,
};

/* the texels the call can sample, in src's coordinates, before wrapping */
static Rectangle
reach(Memtriparam *p)
{
	vlong u0, u1, v0, v1;
	int i;

	u0 = v0 = 1LL<<40;
	u1 = v1 = -(1LL<<40);
	for(i=0; i<p->n; i++){
		if(p->v[i].uv.x < u0) u0 = p->v[i].uv.x;
		if(p->v[i].uv.x > u1) u1 = p->v[i].uv.x;
		if(p->v[i].uv.y < v0) v0 = p->v[i].uv.y;
		if(p->v[i].uv.y > v1) v1 = p->v[i].uv.y;
	}
	return Rect(p->sp.x + (u0>>16) - 2, p->sp.y + (v0>>16) - 2,
		p->sp.x + (u1>>16) + 3, p->sp.y + (v1>>16) + 3);
}

/*
 * Whether src can go through the GPU's sampler (§5.3), the fast path:
 * gl-tri.c's rules. Replicated, a clipr holding every point the call
 * reaches (repeat); else a clipr holding src->r, a transparent border
 * beyond, and an alpha channel (the border is transparent only then).
 */
static int
fastsrc(Memtriparam *p)
{
	Memimage *s;
	MTLPixelFormat f;
	Gimg *g;
	int alpha;

	s = p->src;
	if(nosampler || ((p->mode&Tsmooth) && !samplersmooth))
		return 0;
	if(!pixfmt(s->chan, &f, &alpha) || (g = gimg(s, -1)) == nil || !eqrect(g->r, s->r))
		return 0;
	if(s->flags&Frepl)
		return rectinrect(reach(p), s->clipr);
	return alpha && rectinrect(s->r, s->clipr);
}

/*
 * The texture to sample src from: src's own if Metal takes its format,
 * else the texels the call can read, converted by memdraw (gl-tri.c's
 * srcbind).
 */
static id<MTLTexture>
srcbind(Memtriparam *p, Rectangle *tr, int *alpha)
{
	Memimage *s, *tmp;
	Rectangle r, sc;
	MTLPixelFormat f;
	Gimg *g;
	id<MTLBuffer> b;
	NSUInteger off;
	uchar *q;
	int y, n;

	s = p->src;
	if(pixfmt(s->chan, &f, alpha) && (g = gimg(s, -1)) != nil){
		gpuready(g);
		*tr = g->r;
		return TEX(g);
	}
	if(!pixfmt(s->chan, &f, alpha) && !isgrey(s->chan) && (g = gimg(s, Kconv)) != nil && g->kind == Kconv){
		/* kept converted: loaded again only where the CPU changes it */
		gpuready(g);
		*tr = g->r;
		*alpha = 1;
		return TEX(g);
	}
	if(s->flags&Frepl)
		r = s->r;
	else{
		r = reach(p);
		if(!rectclip(&r, s->r) || !rectclip(&r, s->clipr))
			r = Rect(0, 0, 0, 0);
	}
	*tr = r;
	*alpha = 1;
	if(Dx(r) > maxtex || Dy(r) > maxtex)
		return nil;
	if(stex == nil || Dx(r) > sw || Dy(r) > sh){
		sw = rup(Dx(r) > sw ? Dx(r) : sw);
		sh = rup(Dy(r) > sh ? Dy(r) : sh);
		if(sw > maxtex) sw = maxtex;
		if(sh > maxtex) sh = maxtex;
		stex = newtex(MTLPixelFormatBGRA8Unorm, sw, sh, 0);
		if(stex == nil)
			return nil;
	}
	if(Dx(r) == 0 || Dy(r) == 0)
		return stex;
	tmp = allocmemimage(r, ARGB32);
	if(tmp == nil)
		return nil;
	/* all of r, even outside clipr: a replicated src wraps into r */
	sc = s->clipr;
	s->clipr = s->r;
	memimagedraw(tmp, r, s, r.min, memopaque, ZP, S);
	s->clipr = sc;
	n = 4*Dx(r);
	if((q = upload(n*Dy(r), &b, &off)) == nil){
		freememimage(tmp);
		return nil;
	}
	for(y=r.min.y; y<r.max.y; y++)
		memmove(q + (y - r.min.y)*n, byteaddr(tmp, Pt(r.min.x, y)), n);
	freememimage(tmp);
	[blit() copyFromBuffer:b sourceOffset:off sourceBytesPerRow:n sourceBytesPerImage:n*Dy(r)
		sourceSize:MTLSizeMake(Dx(r), Dy(r), 1)
		toTexture:stex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	return stex;
}

/* the vertices to the GPU: from an upload buffer, or inline when few */
static void
setverts(id<MTLRenderCommandEncoder> e, void *v, int n)
{
	id<MTLBuffer> b;
	NSUInteger off;
	uchar *p;

	if(n <= 4096){
		[e setVertexBytes:v length:n atIndex:0];
		return;
	}
	/* vroom made room, so upload ends no encoder */
	p = upload(n, &b, &off);
	if(p == nil)
		return;
	memmove(p, v, n);
	[e setVertexBuffer:b offset:off atIndex:0];
}

/* room for n bytes of vertices, made before the render encoder is (room) */
static void
vroom(int n)
{
	if(n > 4096 && n <= Arenasz)
		room(n);
}

static MTLScissorRect
scissor(Gimg *g, Rectangle r)
{
	MTLScissorRect s;

	rectclip(&r, g->r);
	s.x = r.min.x - g->r.min.x;
	s.y = r.min.y - g->r.min.y;
	s.width = Dx(r);
	s.height = Dy(r);
	return s;
}

static int
mdraw(Memtriparam *p)
{
	Memimage *dst, *zb, *src;
	Rectangle r, tr;
	Gimg *gd, *gz;
	id<MTLRenderCommandEncoder> e;
	id<MTLRenderPipelineState> ps;
	id<MTLTexture> st;
	MTLViewport vp;
	MTLPixelFormat f;
	Vmap m;
	Tu u;
	int i, n, alpha, salpha, zi, prog;

	dst = p->dst;
	zb = p->zbuf;
	src = p->src;
	r = p->r;
	if(!pixfmt(dst->chan, &f, &alpha))
		return 0;
	if(src->data == dst->data)
		return 0;	/* read while drawn: memdraw's order */
	zi = -1;
	if(zb != nil && (zi = zindex(zb->chan)) < 0)
		return 0;
	if((gd = gimg(dst, -1)) == nil)
		return 0;
	if(Dx(r) + 4 > vmax || Dy(r) + 4 > vmax)
		return 0;	/* the area and a pixel round it in the viewport */
	gz = nil;
	if(zb != nil){
		/* the depth of dst's texel (x, y) must be the depth texture's (x, y) */
		if((gz = gimg(zb, zi)) == nil)
			return 0;
		if(!eqpt(subpt(gd->r.min, dst->r.min), subpt(gz->r.min, zb->r.min)))
			return 0;
		if(!rectinrect(rectaddpt(r, subpt(zb->r.min, dst->r.min)), gz->r))
			return 0;
	}

	/* vertices, culled and clipped, from the texture's origin */
	m.ox = 16*(vlong)gd->r.min.x;
	m.oy = 16*(vlong)gd->r.min.y;
	m.clip = insetrect(rectsubpt(r, gd->r.min), -1);
	m.v = vmax;
	m.vx = (m.clip.min.x + m.clip.max.x)/2 - m.v/2;
	m.vy = (m.clip.min.y + m.clip.max.y)/2 - m.v/2;
	m.fast = fastsrc(p);
	m.repl = (src->flags&Frepl) != 0;
	m.bx = p->sp.x - src->r.min.x;
	m.by = p->sp.y - src->r.min.y;
	m.tw = Dx(src->r);
	m.th = Dy(src->r);
	if(ngv < (p->n/3)*Maxgv){
		ngv = (p->n/3)*Maxgv;
		free(gv);
		gv = malloc(ngv*sizeof gv[0]);
		if(gv == nil){
			ngv = 0;
			return 0;
		}
	}
	n = 0;
	for(i=0; i+3<=p->n; i+=3)
		n += tri(&m, &p->v[i], p->mode, &gv[n]);
	if(n == 0)
		return 1;	/* nothing to draw */

	gpuready(gd);
	if(gz != nil)
		gpuready(gz);
	salpha = 1;
	if((st = srcbind(p, &tr, &salpha)) == nil)
		return 0;
	prog = m.fast ? Ptsampler : Pt0 + 2*((src->flags&Frepl) != 0) + ((p->mode&Tsmooth) != 0);
	ps = getpipe(prog, f, gz != nil ? gz->pf : MTLPixelFormatInvalid, p->op, alpha);
	if(ps == nil)
		return 0;

	memset(&u, 0, sizeof u);
	u.sp[0] = p->sp.x;
	u.sp[1] = p->sp.y;
	u.clip[0] = src->clipr.min.x;
	u.clip[1] = src->clipr.min.y;
	u.clip[2] = src->clipr.max.x;
	u.clip[3] = src->clipr.max.y;
	u.sr[0] = src->r.min.x;
	u.sr[1] = src->r.min.y;
	u.sr[2] = src->r.max.x;
	u.sr[3] = src->r.max.y;
	u.tr[0] = tr.min.x;
	u.tr[1] = tr.min.y;
	u.tr[2] = tr.max.x;
	u.tr[3] = tr.max.y;
	u.tsize[0] = m.tw;
	u.tsize[1] = m.th;
	u.zdiscard = p->op == SoverD;
	u.noalpha = !salpha;

	vroom(n*sizeof gv[0]);
	e = render(gd, gz);
	[e setRenderPipelineState:ps];
	[e setDepthStencilState:zb != nil ? dss[p->mode&Zfuncmask][(p->mode&Zwrite) != 0] : dss[7][0]];
	vp.originX = m.vx;
	vp.originY = m.vy;
	vp.width = m.v;
	vp.height = m.v;
	vp.znear = 0;
	vp.zfar = 1;
	[e setViewport:vp];
	[e setScissorRect:scissor(gd, r)];
	[e setFragmentBytes:&u length:sizeof u atIndex:0];
	[e setFragmentTexture:st atIndex:0];
	[e setFragmentSamplerState:smp[(p->mode&Tsmooth) != 0][m.repl] atIndex:0];
	setverts(e, gv, n*sizeof gv[0]);
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:n];
	gpuwrote(gd, r);
	if(gz != nil && (p->mode&Zwrite))
		gpuwrote(gz, rectaddpt(r, subpt(zb->r.min, dst->r.min)));
	return 1;
}

/*
 * A copy from one image on the GPU to another, as memdraw's S, or
 * SoverD of an opaque src: a frame drawn offscreen copied to the
 * window without crossing to the CPU. A blit, so the same texture
 * format both sides.
 */
static int
hwcopy(Memdrawparam *par, Gimg *g)
{
	Memimage *dst, *src;
	Gimg *gs;
	Rectangle r, sr;
	MTLPixelFormat df, sf;
	int dalpha, salpha, m;

	dst = par->dst;
	src = par->src;
	m = Simplemask|Fullmask;
	if((par->state&(m|Replsrc)) != m || src->data == dst->data)
		return 0;
	if((gs = src->data->hw) == nil || gs->kind != -1 || !samelayout(gs, src))
		return 0;
	if(!pixfmt(dst->chan, &df, &dalpha) || !pixfmt(src->chan, &sf, &salpha) || df != sf)
		return 0;
	if(!(par->op == S || (par->op == SoverD && !salpha)) || (dalpha && !salpha))
		return 0;	/* a blend, or alpha the texture does not hold */
	r = par->r;
	sr = par->sr;
	if(Dx(sr) != Dx(r) || Dy(sr) != Dy(r))
		return 0;
	acq();
	gpuready(gs);
	if(rectinrect(g->cpudirty, r))
		g->cpudirty = Rect(0, 0, 0, 0);
	else
		gpuready(g);
	[blit() copyFromTexture:TEX(gs) sourceSlice:0 sourceLevel:0
		sourceOrigin:MTLOriginMake(sr.min.x - gs->r.min.x, sr.min.y - gs->r.min.y, 0)
		sourceSize:MTLSizeMake(Dx(r), Dy(r), 1)
		toTexture:TEX(g) destinationSlice:0 destinationLevel:0
		destinationOrigin:MTLOriginMake(r.min.x - g->r.min.x, r.min.y - g->r.min.y, 0)];
	gpuwrote(g, r);
	maybesubmit();
	rel();
	return 1;
}

/* a quad over r of g, for pflush's and dfill's vertices (pixel corners, g's coordinates) */
static void
quad(Gv *q, Gimg *g, Rectangle r)
{
	int i;
	static int c[6][2] = { 0,0, 1,0, 0,1, 1,0, 1,1, 0,1 };

	memset(q, 0, 6*sizeof q[0]);
	for(i=0; i<6; i++){
		q[i].pos[0] = 2.0*((c[i][0] ? r.max.x : r.min.x) - g->r.min.x)/Dx(g->r) - 1;
		q[i].pos[1] = 1 - 2.0*((c[i][1] ? r.max.y : r.min.y) - g->r.min.y)/Dy(g->r);
		q[i].pos[3] = 1;
	}
}

static void
fullview(id<MTLRenderCommandEncoder> e, Gimg *g, Rectangle clip)
{
	MTLViewport vp;

	vp.originX = 0;
	vp.originY = 0;
	vp.width = Dx(g->r);
	vp.height = Dy(g->r);
	vp.znear = 0;
	vp.zfar = 1;
	[e setViewport:vp];
	[e setScissorRect:scissor(g, clip)];
}

/* the values of dst's pixel bits v: the channels as the texture holds them, 0..255 */
static void
pixvals(Gimg *g, u32int v, float c[4])
{
	uchar b[4];
	int i;

	for(i=0; i<4; i++)
		b[i] = v >> 8*i;
	if(g->pf == MTLPixelFormatBGRA8Unorm){
		c[0] = b[2]; c[1] = b[1]; c[2] = b[0]; c[3] = b[3];
	}else{
		c[0] = b[0]; c[1] = b[1]; c[2] = b[2]; c[3] = b[3];
	}
}

/*
 * r of g set to pixel bits v, every byte as memdraw's memset of sdval
 * leaves it, alpha or x included: dfs with S of a value, which it
 * writes exactly.
 */
static int
dfill(Gimg *g, Rectangle r, u32int v)
{
	id<MTLRenderCommandEncoder> e;
	id<MTLRenderPipelineState> ps;
	Gv q[6];
	Du u;

	if((ps = getpipe(Pd, g->pf, MTLPixelFormatInvalid, -1, 1)) == nil)
		return 0;
	memset(&u, 0, sizeof u);
	pixvals(g, v, u.scol);
	u.op = S;
	u.mval = 255;
	u.dalpha = 1;
	quad(q, g, r);
	e = render(g, nil);
	[e setRenderPipelineState:ps];
	[e setDepthStencilState:dss[7][0]];
	fullview(e, g, r);
	[e setFragmentBytes:&u length:sizeof u atIndex:0];
	[e setFragmentTexture:dummy atIndex:0];
	[e setFragmentTexture:dummy atIndex:1];
	[e setFragmentTexture:dummy atIndex:2];
	[e setVertexBytes:q length:sizeof q atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	return 1;
}

/*
 * Lines, polys and small fills (§8.2 point 4, tolerance tier "within
 * one pixel"): gl-tri.c's batch. A convex poly of one value that
 * hides what is under it (S, or SoverD with an opaque src) waits with
 * those of the same dst, value and clipping, drawn in one draw
 * (pflush) when anything else is done with the GPU or the CPU's copy.
 * Disc ends and fills are exact; poly edges may differ by a pixel.
 */
enum { Pmax = 3*4096 };	/* vertices a batch */

static struct
{
	Gimg	*g;
	int	dalpha;
	u32int	rgba;
	Rectangle	clip;	/* dst->clipr when they came */
	Rectangle	bb;	/* what they cover */
	Gv	*v;
	int	n;
	int	busy;	/* in pflush */
} pb;

static int	nobatch;	/* $devdrawglpoly=0: memdraw draws them */

static int
pending(void)
{
	return pb.n > 0 && !pb.busy;
}

static int
pendingon(Gimg *g)
{
	return pending() && pb.g == g;
}

static void
pflush(void)
{
	id<MTLRenderCommandEncoder> e;
	id<MTLRenderPipelineState> ps;
	Gimg *g;
	Du u;
	u32int c;

	if(!pending())
		return;
	pb.busy = 1;
	acq();
	g = pb.g;
	gpuready(g);
	if((ps = getpipe(Pd, g->pf, MTLPixelFormatInvalid, -1, 1)) != nil){
		memset(&u, 0, sizeof u);
		c = pb.rgba;
		u.scol[0] = c>>24;
		u.scol[1] = (c>>16)&0xFF;
		u.scol[2] = (c>>8)&0xFF;
		u.scol[3] = c&0xFF;
		u.op = S;
		u.mval = 255;
		u.dalpha = pb.dalpha;
		vroom(pb.n*sizeof(Gv));
		e = render(g, nil);
		[e setRenderPipelineState:ps];
		[e setDepthStencilState:dss[7][0]];
		fullview(e, g, pb.clip);
		[e setFragmentBytes:&u length:sizeof u atIndex:0];
		[e setFragmentTexture:dummy atIndex:0];
		[e setFragmentTexture:dummy atIndex:1];
		[e setFragmentTexture:dummy atIndex:2];
		setverts(e, pb.v, pb.n*sizeof(Gv));
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:pb.n];
		gpuwrote(g, pb.bb);
	}
	pb.n = 0;
	pb.g = nil;
	maybesubmit();
	rel();
	pb.busy = 0;
}

/*
 * Ready to take n more vertices of value rgba (memdraw's, of src) for
 * dst: nil when it cannot (memdraw draws it). Another dst, value or
 * clipping first draws those waiting.
 */
static Gimg*
pbatch(Memimage *dst, Memimage *src, int op, int n)
{
	Gimg *g;
	MTLPixelFormat f;
	u32int rgba;
	int alpha;

	if(!on || nobatch || nohwgen)
		return nil;
	g = dst->data->hw;
	if(g == nil || g->kind != -1 || !samelayout(g, dst) || !pixfmt(dst->chan, &f, &alpha))
		return nil;
	if(!(src->flags&Frepl) || Dx(src->r) != 1 || Dy(src->r) != 1 || src->data == dst->data)
		return nil;
	if(Dx(dst->clipr) > vmax || Dy(dst->clipr) > vmax || !rectinrect(dst->clipr, g->r))
		return nil;
	memsync(src, src->r, Mread);
	rgba = _imgtorgba(src, pixelbits(src, src->r.min));
	if(op != S && !(op == SoverD && (rgba&0xFF) == 0xFF))
		return nil;
	if(n > Pmax)
		return nil;
	if(pb.n > 0 && (pb.g != g || pb.rgba != rgba || !eqrect(pb.clip, dst->clipr) || pb.n+n > Pmax))
		pflush();
	if(pb.v == nil && (pb.v = mallocz(Pmax*sizeof(Gv), 1)) == nil)
		return nil;
	if(pb.n == 0){
		pb.g = g;
		pb.dalpha = alpha;
		pb.rgba = rgba;
		pb.clip = dst->clipr;
		pb.bb = Rect(0, 0, 0, 0);
	}
	return g;
}

/* a vertex at x, y in dst's coordinates, pixels (centres at +0.5) */
static void
pvert(Gimg *g, double x, double y)
{
	Gv *v;

	v = &pb.v[pb.n++];
	v->pos[0] = 2*(x - g->r.min.x)/Dx(g->r) - 1;
	v->pos[1] = 1 - 2*(y - g->r.min.y)/Dy(g->r);
	v->pos[2] = 0;
	v->pos[3] = 1;
}

static void
pcover(Rectangle r)
{
	if(!rectclip(&r, pb.clip))
		return;
	if(rempty(pb.bb))
		pb.bb = r;
	else
		combinerect(&pb.bb, r);
}

static void
prect(Gimg *g, Rectangle r)
{
	pvert(g, r.min.x, r.min.y);
	pvert(g, r.max.x, r.min.y);
	pvert(g, r.min.x, r.max.y);
	pvert(g, r.max.x, r.min.y);
	pvert(g, r.max.x, r.max.y);
	pvert(g, r.min.x, r.max.y);
	pcover(r);
}

/* memfillpolyhook: a convex poly, as a fan */
static int
mtlfillpoly(Memimage *dst, Point *vert, int nvert, int wind, Memimage *src, int fixshift, int op)
{
	Gimg *g;
	vlong cr;
	int i, sign, s1;
	double f;
	Point a, b, c;
	Rectangle bb;

	USED(wind);
	if(nvert < 3)
		return 0;
	/* convex: every turn the same way (ignoring straight ones) */
	sign = 0;
	for(i=0; i<nvert; i++){
		a = vert[i];
		b = vert[(i+1)%nvert];
		c = vert[(i+2)%nvert];
		cr = (vlong)(b.x-a.x)*(c.y-b.y) - (vlong)(b.y-a.y)*(c.x-b.x);
		if(cr == 0)
			continue;
		s1 = cr > 0 ? 1 : -1;
		if(sign == 0)
			sign = s1;
		else if(s1 != sign)
			return 0;
	}
	if(sign == 0)
		return 0;	/* no area: memdraw's detail may still draw pixels */
	/* simple too: going round it x changes direction twice */
	{
		int d, d0, nch;

		d0 = 0;
		nch = 0;
		for(i=0; i<=nvert; i++){
			d = vert[(i+1)%nvert].x - vert[i%nvert].x;
			d = d > 0 ? 1 : d < 0 ? -1 : 0;
			if(d == 0)
				continue;
			if(d0 != 0 && d != d0)
				nch++;
			d0 = d;
		}
		if(nch > 2)	/* the first edge again closes the loop */
			return 0;
	}
	if((g = pbatch(dst, src, op, 3*(nvert-2))) == nil)
		return 0;
	f = 1.0/(1<<fixshift);
	bb = Rect(vert[0].x, vert[0].y, vert[0].x, vert[0].y);
	for(i=1; i+1<nvert; i++){
		pvert(g, vert[0].x*f, vert[0].y*f);
		pvert(g, vert[i].x*f, vert[i].y*f);
		pvert(g, vert[i+1].x*f, vert[i+1].y*f);
	}
	for(i=0; i<nvert; i++){
		if(vert[i].x < bb.min.x) bb.min.x = vert[i].x;
		if(vert[i].y < bb.min.y) bb.min.y = vert[i].y;
		if(vert[i].x > bb.max.x) bb.max.x = vert[i].x;
		if(vert[i].y > bb.max.y) bb.max.y = vert[i].y;
	}
	bb.min.x >>= fixshift;
	bb.min.y >>= fixshift;
	bb.max.x = (bb.max.x >> fixshift) + 1;
	bb.max.y = (bb.max.y >> fixshift) + 1;
	pcover(bb);
	return 1;
}

/* memdischook: a line's disc end, the brush's rows of set pixels (exact) */
static int
mtldisc(Memimage *dst, Rectangle r, Memimage *brush, Memimage *src, int op)
{
	Gimg *g;
	uchar *b;
	int x, y, x0, n;

	if(op != SoverD || brush->depth != 1)
		return 0;	/* under S the brush's clear pixels are zeroed */
	n = 0;
	for(y=0; y<Dy(r); y++){
		b = byteaddr(brush, Pt(0, y));
		for(x=0; x<Dx(r); x++)
			if((b[x>>3]>>(7-(x&7)) & 1) && (x == 0 || !(b[(x-1)>>3]>>(7-((x-1)&7)) & 1)))
				n++;
	}
	if((g = pbatch(dst, src, op, 6*n)) == nil)
		return 0;
	for(y=0; y<Dy(r); y++){
		b = byteaddr(brush, Pt(0, y));
		x0 = -1;
		for(x=0; x<=Dx(r); x++){
			if(x < Dx(r) && (b[x>>3]>>(7-(x&7)) & 1)){
				if(x0 < 0)
					x0 = x;
			}else if(x0 >= 0){
				prect(g, Rect(r.min.x+x0, r.min.y+y, r.min.x+x, r.min.y+y+1));
				x0 = -1;
			}
		}
	}
	return 1;
}

/*
 * hwdraw: gl-tri.c's. An opaque colour over an image on the GPU
 * (memoptdraw's memset of sdval) is a fill there; copies between
 * images on the GPU (hwcopy); small fills and spans batched; any other
 * 'd' large enough (hwgen).
 */
int
hwdraw(Memdrawparam *par)
{
	Memimage *dst;
	Gimg *g;
	Rectangle r;
	int m, ok;

	dst = par->dst;
	if(!on)
		return 0;
	g = dst->data->hw;
	if(g == nil && par->src->data->hw != nil && !nowin && mtlwinimg(dst)){
		/* a window's image, about to get a frame drawn on the GPU */
		acq();
		g = gimg(dst, -1);
		rel();
	}
	if(g == nil || g->kind != -1 || !samelayout(g, dst))
		return 0;
	if(hwcopy(par, g))
		return 1;
	m = Simplesrc|Fullsrc|Simplemask|Fullmask;
	if((par->state&m) != m || (par->op != S && par->op != SoverD))
		return hwgen(par, g);
	r = par->r;
	if(Dx(r)*Dy(r) < hwgenmin && !rectinrect(g->cpudirty, r)){
		/* a span of a line or poly, or another small fill: batched */
		if(pbatch(dst, par->src, par->op, 6) != nil){
			prect(g, r);
			return 1;
		}
		return 0;
	}
	acq();
	if(rectinrect(g->cpudirty, r))
		g->cpudirty = Rect(0, 0, 0, 0);	/* all of it painted over */
	else
		gpuready(g);
	ok = dfill(g, r, par->sdval);
	if(ok){
		gpuwrote(g, r);
		maybesubmit();
	}
	rel();
	return ok;
}

/*
 * The texture to sample m from, for hwgen: colour (*mode 1, its alpha
 * as a mask) or a mask's grey (2).
 */
static Gimg*
sampled(Memimage *m, Rectangle q, int *mode)
{
	Gimg *g;
	MTLPixelFormat f;
	int a, k;

	if(m->flags&Frepl){
		if(!rectinrect(q, m->clipr))
			return nil;
	}
	if(pixfmt(m->chan, &f, &a))
		k = -1;
	else if(isgrey(m->chan))
		k = Kgrey;
	else
		k = Kconv;	/* as ARGB32 */
	*mode = k == Kgrey ? 2 : 1;
	g = gimg(m, k);
	if(g == nil || g->kind != k || !samelayout(g, m))
		return nil;
	return g;
}

/* a texture of at least w×h for a copy of dst's pixels, in dst's format */
static id<MTLTexture>
dcopytex(MTLPixelFormat f, int w, int h)
{
	int i;

	i = f == MTLPixelFormatRGBA8Unorm;
	if(dcopy[i] != nil && dcopy[i].width >= w && dcopy[i].height >= h)
		return dcopy[i];
	if(dcopy[i] != nil){
		if(w < dcopy[i].width)
			w = dcopy[i].width;
		if(h < dcopy[i].height)
			h = dcopy[i].height;
	}
	dcopy[i] = newtex(f, rup(w), rup(h), 0);
	return dcopy[i];
}

/*
 * Any 'd' to an image on the GPU (§8.2): gl-tri.c's hwgen1. src and
 * mask as textures, or values when 1×1 replicated; dst copied first
 * where the op reads it.
 */
static int
hwgen1(Memdrawparam *par, Gimg *gd)
{
	Memimage *dst, *src, *mask;
	Gimg *gs, *gm;
	Rectangle r, rr;
	id<MTLRenderCommandEncoder> e;
	id<MTLRenderPipelineState> ps;
	id<MTLTexture> dt;
	MTLPixelFormat f;
	Gv q[6];
	Du u;
	u32int c;
	int dalpha, salpha, smode, mmode, dread, op, i, mv;

	dst = par->dst;
	src = par->src;
	mask = par->mask;
	r = par->r;
	op = par->op;
	if(nohwgen || !pixfmt(dst->chan, &f, &dalpha))
		return 0;
	if(op == D)
		return 1;
	if(src->data == dst->data || mask->data == dst->data)
		return 0;	/* read while drawn */
	if(Dx(r)*Dy(r) < hwgenmin)
		return 0;
	if(Dx(r) > vmax || Dy(r) > vmax)
		return 0;

	memset(&u, 0, sizeof u);
	gs = nil;
	salpha = 1;
	if(par->state&Simplesrc)
		smode = 0;
	else{
		if((gs = sampled(src, par->sr, &smode)) == nil || smode != 1)
			return 0;
		pixfmt(src->chan, &f, &salpha);
	}
	gm = nil;
	mv = 255;
	if(par->state&Fullmask)
		mmode = 0;
	else if(par->state&Simplemask){
		/* memdraw's mask value: alpha, or grey where there is none */
		mmode = 0;
		if(mask->chan == GREY1 || mask->chan == GREY2 || mask->chan == GREY4 || mask->chan == GREY8)
			mv = par->mrgba >> 24;
		else if(pixfmt(mask->chan, &f, &i) && i)
			mv = par->mrgba & 0xFF;
		else
			return 0;
	}else{
		if((gm = sampled(mask, par->mr, &mmode)) == nil)
			return 0;
		if(mmode == 1 && !(pixfmt(mask->chan, &f, &i) && i))
			return 0;	/* a colour mask without alpha: memdraw makes grey of it */
	}
	pixfmt(dst->chan, &f, &dalpha);
	dread = !(op == Clear || op == S || ((op == SinD || op == SoutD) && !dalpha));
	if((ps = getpipe(Pd, f, MTLPixelFormatInvalid, -1, 1)) == nil)
		return 0;

	gpuready(gd);
	if(gs != nil)
		gpuready(gs);
	if(gm != nil)
		gpuready(gm);
	rr = rectsubpt(r, gd->r.min);
	dt = dummy;
	if(dread){
		if((dt = dcopytex(f, Dx(r), Dy(r))) == nil)
			return 0;
		[blit() copyFromTexture:TEX(gd) sourceSlice:0 sourceLevel:0
			sourceOrigin:MTLOriginMake(rr.min.x, rr.min.y, 0) sourceSize:MTLSizeMake(Dx(r), Dy(r), 1)
			toTexture:dt destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
		u.dorg[0] = r.min.x;
		u.dorg[1] = r.min.y;
		u.dsize[0] = Dx(r);
		u.dsize[1] = Dy(r);
	}
	u.dread = dread;
	u.dalpha = dalpha;
	u.dmin[0] = gd->r.min.x;
	u.dmin[1] = gd->r.min.y;
	u.op = op;
	u.smode = smode;
	if(gs == nil){
		c = par->srgba;
		u.scol[0] = c>>24;
		u.scol[1] = (c>>16)&0xFF;
		u.scol[2] = (c>>8)&0xFF;
		u.scol[3] = c&0xFF;
	}else{
		u.srepl = (src->flags&Frepl) != 0;
		u.salpha = salpha;
		u.sr[0] = src->r.min.x;
		u.sr[1] = src->r.min.y;
		u.sr[2] = src->r.max.x;
		u.sr[3] = src->r.max.y;
		u.sdelta[0] = par->sr.min.x - r.min.x;
		u.sdelta[1] = par->sr.min.y - r.min.y;
		u.sorg[0] = gs->r.min.x;
		u.sorg[1] = gs->r.min.y;
		u.ssize[0] = Dx(gs->r);
		u.ssize[1] = Dy(gs->r);
	}
	u.mmode = mmode;
	u.mval = mv;
	if(gm != nil){
		u.mrepl = (mask->flags&Frepl) != 0;
		u.mr[0] = mask->r.min.x;
		u.mr[1] = mask->r.min.y;
		u.mr[2] = mask->r.max.x;
		u.mr[3] = mask->r.max.y;
		u.mdelta[0] = par->mr.min.x - r.min.x;
		u.mdelta[1] = par->mr.min.y - r.min.y;
		u.morg[0] = gm->r.min.x;
		u.morg[1] = gm->r.min.y;
		u.msize[0] = Dx(gm->r);
		u.msize[1] = Dy(gm->r);
	}

	quad(q, gd, r);
	e = render(gd, nil);
	[e setRenderPipelineState:ps];
	[e setDepthStencilState:dss[7][0]];
	fullview(e, gd, r);
	[e setFragmentBytes:&u length:sizeof u atIndex:0];
	[e setFragmentTexture:gs != nil ? TEX(gs) : dummy atIndex:0];
	[e setFragmentTexture:gm != nil ? TEX(gm) : dummy atIndex:1];
	[e setFragmentTexture:dt atIndex:2];
	[e setVertexBytes:q length:sizeof q atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	gpuwrote(gd, r);
	maybesubmit();
	return 1;
}

static int
hwgen(Memdrawparam *par, Gimg *gd)
{
	int ok;

	/* refused before taking the context, which costs (spans of lines) */
	if(nohwgen || Dx(par->r)*Dy(par->r) < hwgenmin)
		return 0;
	acq();
	ok = hwgen1(par, gd);
	rel();
	return ok;
}

/* hwbufcopy: a depth buffer on the GPU cleared there, from a replicated 1×1 */
int
hwbufcopy(Memimage *dst, Rectangle r, Memimage *src, Point sp)
{
	id<MTLRenderCommandEncoder> e;
	id<MTLRenderPipelineState> ps;
	Gimg *g;
	Gv q[6];
	u32int v;
	float fv, *fp;
	int x, y;

	USED(sp);
	if(!on || (g = dst->data->hw) == nil || g->kind < 0 || g->kind >= Nz || !samelayout(g, dst))
		return 0;
	if(!(src->flags&Frepl) || Dx(src->r) != 1 || Dy(src->r) != 1 || src->data->hw != nil)
		return 0;
	v = pixelbits(src, src->r.min);
	acq();
	if((ps = getpipe(Pz, MTLPixelFormatInvalid, g->pf, -1, 0)) == nil){
		rel();
		return 0;
	}
	if(rectinrect(g->cpudirty, r))
		g->cpudirty = Rect(0, 0, 0, 0);
	else
		gpuready(g);
	switch(g->kind){
	case 0:
		fv = ((v & 0xFFFF) + 0.25)/65535.0;
		break;
	case 1:
		fv = (v >> 8) * (1.0/16777216.0);
		g->xbits = v & 0xFF;
		break;
	default:
		fv = v * (1.0/4294967296.0);
		break;
	}
	if(g->shadow != nil){
		/* agreed on nothing there: the read back writes every depth */
		x = r.min.x - g->r.min.x;
		for(y=r.min.y - g->r.min.y; y<r.max.y - g->r.min.y; y++){
			fp = g->shadow + y*Dx(g->r) + x;
			for(x=0; x<Dx(r); x++)
				fp[x] = -1;
			x = r.min.x - g->r.min.x;
		}
	}
	quad(q, g, r);
	e = render(nil, g);
	[e setRenderPipelineState:ps];
	[e setDepthStencilState:dss[7][1]];
	fullview(e, g, r);
	[e setFragmentBytes:&fv length:sizeof fv atIndex:0];
	[e setVertexBytes:q length:sizeof q atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	gpuwrote(g, r);
	maybesubmit();
	rel();
	return 1;
}

/*
 * The platform shows r of window image m from texture tex: copied
 * there on the GPU, after what the CPU changed is loaded. 0 when m is
 * not on the GPU: the platform loads it from memory.
 */
int
mtlwinflush(Memimage *m, Rectangle r, void *tex)
{
	id<MTLTexture> t;
	Gimg *g;

	if(!on || (g = m->data->hw) == nil || g->kind != -1 || !samelayout(g, m))
		return 0;
	if(nowin){
		memsync(m, r, Mread);
		return 0;
	}
	t = (__bridge id<MTLTexture>)tex;
	if(!rectclip(&r, g->r) || !rectclip(&r, Rect(0, 0, t.width, t.height)))
		return 1;
	acq();
	gpuready(g);
	[blit() copyFromTexture:TEX(g) sourceSlice:0 sourceLevel:0
		sourceOrigin:MTLOriginMake(r.min.x - g->r.min.x, r.min.y - g->r.min.y, 0)
		sourceSize:MTLSizeMake(Dx(r), Dy(r), 1)
		toTexture:t destinationSlice:0 destinationLevel:0
		destinationOrigin:MTLOriginMake(r.min.x, r.min.y, 0)];
	submit(0);
	st.nflush++;
	rel();
	return 1;
}

/*
 * The start-up test (§5.5): gl-tri.c's. Pairs of triangles sharing an
 * edge, with vertices on half pixels, must cover each pixel once, as
 * memdraw does; random triangles give each depth format its tier.
 */
enum
{
	Tile	= 32,
	Ntile	= 8,	/* a side */
	Side	= Tile*Ntile,
	Nbq	= (Side/8)*(Side/8),
};

static uvlong	seed;

static u32int
rnd(void)
{
	seed ^= seed << 13;
	seed ^= seed >> 7;
	seed ^= seed << 17;
	return seed >> 16;
}

static Memimage*
mkimg(u32int chan, int byte)
{
	Memimage *m;
	int y;

	m = allocmemimage(Rect(0, 0, Side, Side), chan);
	if(m == nil)
		return nil;
	for(y=0; y<Side; y++)
		memset(byteaddr(m, Pt(0, y)), byte, Side*m->depth/8);
	return m;
}

static void
drawboth(int gpu, Memimage *dst, Memimage *zb, Memimage *src, Vertex *v, int n, u32int mode)
{
	Memtriparam p;
	int exact;

	p.dst = dst;
	p.zbuf = zb;
	p.src = src;
	p.sp = ZP;
	p.v = v;
	p.n = n;
	p.mode = mode;
	p.op = S;
	if(memtriarea(dst, v, n, &p.r) == 0)
		return;
	if(gpu){
		if(!mdraw(&p))
			on = 0;
		return;
	}
	exact = memtriexact;
	memtriexact = 1;
	_memtridraw(&p, p.r, subpt(zb != nil ? zb->r.min : dst->r.min, dst->r.min));
	memtriexact = exact;
}

static u32int
px(Memimage *m, int x, int y)
{
	uchar *p;
	u32int w;
	int k;

	memsync(m, m->r, Mread);
	p = byteaddr(m, Pt(x, y));
	w = 0;
	for(k=0; k<m->depth/8; k++)
		w |= (u32int)p[k] << 8*k;
	return w;
}

static vlong
area(Vertex *a, Vertex *b, Vertex *c)
{
	return ((vlong)b->xy.x - a->xy.x)*((vlong)c->xy.y - a->xy.y)
		- ((vlong)b->xy.y - a->xy.y)*((vlong)c->xy.x - a->xy.x);
}

static void
halfpix(Vertex *v, int t)
{
	memset(v, 0, sizeof *v);
	v->xy.x = 16*((t%Ntile)*Tile + 2) + 8*(rnd()%57);
	v->xy.y = 16*((t/Ntile)*Tile + 2) + 8*(rnd()%57);
	v->q = 1;
	v->c = ~0;
}

/* pixel x, y's centre lies on edge a-b (its ends included) */
static int
onseg(Vertex *a, Vertex *b, int x, int y)
{
	vlong px, py;

	px = 16*(vlong)x + 8;
	py = 16*(vlong)y + 8;
	if(((vlong)b->xy.x - a->xy.x)*(py - a->xy.y) != ((vlong)b->xy.y - a->xy.y)*(px - a->xy.x))
		return 0;
	return px >= (a->xy.x < b->xy.x ? a->xy.x : b->xy.x) && px <= (a->xy.x > b->xy.x ? a->xy.x : b->xy.x)
		&& py >= (a->xy.y < b->xy.y ? a->xy.y : b->xy.y) && py <= (a->xy.y > b->xy.y ? a->xy.y : b->xy.y);
}

static int
onedge(Vertex *v, int x, int y)
{
	return onseg(&v[0], &v[1], x, y) || onseg(&v[1], &v[2], x, y) || onseg(&v[2], &v[0], x, y);
}

static int
atvertex(Vertex *v, int x, int y)
{
	int k;

	for(k=0; k<3; k++)
		if(v[k].xy.x == 16*x+8 && v[k].xy.y == 16*y+8)
			return 1;
	return 0;
}

static void
selftest(void)
{
	static int zchan[Nz] = { Z16, Z24X8, ZAUTO };
	static int zbits[Nz] = { 16, 24, 32 };
	static char *tiername[] = { "gold", "silver", "bronze", "iron" };
	Vertex t1[3*Ntile*Ntile], t2[3*Ntile*Ntile], *v;
	static Vertex bq[6*Nbq];	/* 8×8 quads */
	Memimage *src, *g1, *g2, *r1, *r2, *zr, *zg;
	double m[Ntile*Ntile], a, b, A, e, unit, bound, worst[Nz];
	int i, j, k, x, y, ncov, gap, tie, tier[Nz];
	u32int z, kz;

	seed = 88172645463325252ULL;
	src = allocmemimage(Rect(0, 0, 1, 1), ARGB32);
	g1 = mkimg(ARGB32, 0);
	g2 = mkimg(ARGB32, 0);
	r1 = mkimg(ARGB32, 0);
	r2 = mkimg(ARGB32, 0);
	zr = mkimg(ZAUTO, 0xFF);
	if(src == nil || g1 == nil || g2 == nil || r1 == nil || r2 == nil || zr == nil){
		on = 0;
		return;
	}
	src->flags |= Frepl;
	src->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
	memfillcolor(src, DWhite);

	/* coverage: t2 shares t1's edge 0-1, and lies on its other side */
	for(i=0; i<Ntile*Ntile; i++){
		v = &t1[3*i];
		do{
			for(k=0; k<3; k++)
				halfpix(&v[k], i);
		}while(area(&v[0], &v[1], &v[2]) == 0);
		t2[3*i] = v[1];
		t2[3*i+1] = v[0];
		do
			halfpix(&t2[3*i+2], i);
		while(area(&v[0], &v[1], &t2[3*i+2]) == 0
			|| (area(&v[0], &v[1], &t2[3*i+2]) > 0) == (area(&v[0], &v[1], &v[2]) > 0));
	}
	drawboth(1, g1, nil, src, t1, nelem(t1), 0);
	drawboth(1, g2, nil, src, t2, nelem(t2), 0);
	drawboth(0, r1, nil, src, t1, nelem(t1), 0);
	drawboth(0, r2, nil, src, t2, nelem(t2), 0);
	gap = tie = 0;
	for(y=0; y<Side; y++)
	for(x=0; x<Side; x++){
		int gn, rn;

		gn = (px(g1, x, y) != 0) + (px(g2, x, y) != 0);
		rn = (px(r1, x, y) != 0) + (px(r2, x, y) != 0);
		v = &t1[3*((y/Tile)*Ntile + x/Tile)];
		if(gn != rn){
			if(gn < 2 && (onedge(v, x, y) || onedge(&t2[v - t1], x, y))
			&& !(gn == 0 && onseg(&v[0], &v[1], x, y) && !atvertex(v, x, y)))
				tie++;
			else
				gap++;
		}else if((px(g1, x, y) != 0) != (px(r1, x, y) != 0))
			tie++;
	}
	mtltest.coverage = gap ? 0 : tie ? 1 : 2;

	/* depth: any triangle in each tile, z anything or nearly flat */
	for(i=0; i<Ntile*Ntile; i++){
		v = &t1[3*i];
		do{
			z = rnd() << 16 ^ rnd();
			for(k=0; k<3; k++){
				memset(&v[k], 0, sizeof v[k]);
				v[k].xy.x = 16*(i%Ntile)*Tile + rnd()%(16*Tile);
				v[k].xy.y = 16*(i/Ntile)*Tile + rnd()%(16*Tile);
				v[k].z = i&1 ? rnd() << 16 ^ rnd() : z + rnd()%(1 << (8 + i%20));
				v[k].q = 1;
				v[k].c = ~0;
			}
			A = area(&v[0], &v[1], &v[2]);
		}while(A == 0);
		a = b = 0;
		for(k=0; k<3; k++){
			Vertex *p, *q;

			p = &v[(k+1)%3];
			q = &v[(k+2)%3];
			a += -((double)q->xy.y - p->xy.y)*16/A*v[k].z;
			b += ((double)q->xy.x - p->xy.x)*16/A*v[k].z;
		}
		m[i] = (fabs(a) > fabs(b) ? fabs(a) : fabs(b)) / 4294967296.0;
	}
	memfillcolor(r1, 0);
	drawboth(0, r1, zr, src, t1, nelem(t1), Zalways|Zwrite);
	ncov = 0;
	for(j=0; j<Nz && on; j++){
		zg = mkimg(zchan[j], 0xFF);
		if(zg == nil){
			on = 0;
			break;
		}
		memfillcolor(g1, 0);
		drawboth(1, g1, zg, src, t1, nelem(t1), Zalways|Zwrite);
		worst[j] = 0;
		tier[j] = 0;
		mtltest.npix[j] = 0;
		for(y=0; y<Side; y++)
		for(x=0; x<Side; x++){
			if(px(g1, x, y) == 0 || px(r1, x, y) == 0){
				if(j == 0 && (px(g1, x, y) != 0) != (px(r1, x, y) != 0))
					ncov++;
				continue;
			}
			mtltest.npix[j]++;
			z = px(zr, x, y);
			kz = px(zg, x, y);
			if(j == 1)
				kz >>= 8;
			if(j < 2){
				unit = 1 << (32 - zbits[j]);
				e = fabs((double)kz - (z >> (32 - zbits[j])));
			}else{
				frexp(kz/4294967296.0, &k);
				unit = ldexp(1, k + 8);
				if(unit < 1)
					unit = 1;
				e = fabs((double)kz - z)/unit;
			}
			i = (y/Tile)*Ntile + x/Tile;
			bound = 1 + (ldexp(1, -21) + m[i]/64)*4294967296.0/unit;
			if(e/bound > worst[j])
				worst[j] = e/bound;
			if(e <= 1)
				k = 0;
			else if(e <= bound)
				k = 1;
			else if(e <= 1 + (ldexp(1, -13) + m[i]/64)*4294967296.0/unit)
				k = 2;
			else
				k = 3;
			if(k > tier[j])
				tier[j] = k;
		}
		mtltest.tier[j] = tiername[tier[j]];
		mtltest.worst[j] = worst[j];
		freememimage(zg);
	}
	if(ncov && mtltest.coverage == 2)
		mtltest.coverage = 1;

	/*
	 * Bilinear through the sampler against the shader's own, exact
	 * (§5.4), for its colour tier (§5.5, Q50). Only an iron sampler
	 * is passed over, for the shader.
	 */
	freememimage(src);
	src = allocmemimage(Rect(0, 0, 7, 5), ARGB32);
	if(src != nil){
		uchar b[7*5*4];

		for(i=0; i<sizeof b; i++)
			b[i] = rnd();
		loadmemimage(src, src->r, b, sizeof b);
		src->flags |= Frepl;
		src->clipr = Rect(-0x3FFFFFFF, -0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF);
		/* one sample point per quad, u, v the same on its six vertices (§4) */
		memset(bq, 0, sizeof bq);
		for(i=0; i<Nbq; i++){
			x = rnd()%(14<<16) - (7<<16);
			y = rnd()%(10<<16) - (5<<16);
			for(k=0; k<6; k++){
				bq[6*i+k].xy.x = 16*((i%32)*8 + ((k == 1 || k == 2 || k == 4) ? 8 : 0));
				bq[6*i+k].xy.y = 16*((i/32)*8 + ((k == 2 || k == 4 || k == 5) ? 8 : 0));
				bq[6*i+k].c = 0xFFFFFFFF;
				bq[6*i+k].q = 1;
				bq[6*i+k].uv = Pt(x, y);
			}
		}
		memfillcolor(g1, 0);
		memfillcolor(g2, 0);
		drawboth(1, g1, nil, src, bq, 6*Nbq, Tsmooth);
		nosampler = 1;
		drawboth(1, g2, nil, src, bq, 6*Nbq, Tsmooth);
		nosampler = 0;
		mtltest.bilinear = 0;
		for(y=0; y<Side; y++)
		for(x=0; x<Side; x++){
			z = px(g1, x, y);
			kz = px(g2, x, y);
			for(k=0; k<32; k+=8){
				i = abs((int)(z>>k & 0xFF) - (int)(kz>>k & 0xFF));
				if(i > mtltest.bilinear)
					mtltest.bilinear = i;
			}
		}
		k = mtltest.bilinear <= 1 ? 0 : mtltest.bilinear <= 2 ? 1 : mtltest.bilinear <= 4 ? 2 : 3;
		mtltest.ctier = tiername[k];
		mtltest.cbound = k == 0 ? 1 : k == 1 ? 2 : k == 2 ? 4 : 255;
		samplersmooth = k < 3;
		if(!samplersmooth)
			mtltest.cbound = 1;	/* the shader's, gold */
	}
	freememimage(src);
	freememimage(g1);
	freememimage(g2);
	freememimage(r1);
	freememimage(r2);
	freememimage(zr);
}

static id<MTLLibrary>
library(char *defs, char *src)
{
	MTLCompileOptions *opt;
	id<MTLLibrary> lib;
	NSError *err;
	NSString *s;

	opt = [MTLCompileOptions new];
	/* the shaders' sums are exact in fast math too: mtltest -d */
	opt.fastMathEnabled = YES;
	s = [NSString stringWithFormat:@"%s%s%s", defs, common, src];
	err = nil;
	lib = [dev newLibraryWithSource:s options:opt error:&err];
	if(lib == nil)
		fprint(2, "devdraw: metal shaders: %s\n", err != nil ? [[err description] UTF8String] : "failed");
	return lib;
}

static int
mkprogs(void)
{
	id<MTLLibrary> lib;
	char defs[96];
	int i;

	for(i=0; i<5; i++){
		snprint(defs, sizeof defs, "#define REPL %d\n#define SMOOTH %d\n#define SAMPLER %d\n",
			i < 4 ? i>>1 : 0, i < 4 ? i&1 : 0, i == 4);
		if((lib = library(defs, tfs)) == nil)
			return 0;
		vfunc[i] = [lib newFunctionWithName:@"vs"];
		ffunc[i] = [lib newFunctionWithName:@"fs"];
	}
	if((lib = library("", dfs)) == nil)
		return 0;
	vfunc[Pd] = [lib newFunctionWithName:@"vs"];
	ffunc[Pd] = [lib newFunctionWithName:@"dfs"];
	if((lib = library("", zfs)) == nil)
		return 0;
	vfunc[Pz] = [lib newFunctionWithName:@"vs"];
	ffunc[Pz] = [lib newFunctionWithName:@"zfs"];
	for(i=0; i<Nprog; i++)
		if(vfunc[i] == nil || ffunc[i] == nil)
			return 0;
	return 1;
}

static void
mkstates(void)
{
	MTLSamplerDescriptor *sd;
	MTLDepthStencilDescriptor *dd;
	MTLTextureDescriptor *td;
	int i, j;

	for(i=0; i<2; i++)
	for(j=0; j<2; j++){
		sd = [MTLSamplerDescriptor new];
		sd.minFilter = sd.magFilter = i ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
		sd.sAddressMode = sd.tAddressMode = j ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToBorderColor;
		sd.borderColor = MTLSamplerBorderColorTransparentBlack;
		sd.normalizedCoordinates = YES;
		smp[i][j] = [dev newSamplerStateWithDescriptor:sd];
	}
	for(i=0; i<8; i++)
	for(j=0; j<2; j++){
		dd = [MTLDepthStencilDescriptor new];
		dd.depthCompareFunction = (MTLCompareFunction)i;	/* memdraw's Zfunc order is Metal's */
		dd.depthWriteEnabled = j;
		dss[i][j] = [dev newDepthStencilStateWithDescriptor:dd];
	}
	td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:1 height:1 mipmapped:NO];
	td.usage = MTLTextureUsageShaderRead;
	td.storageMode = MTLStorageModePrivate;
	dummy = [dev newTextureWithDescriptor:td];
}

/*
 * Make the device's state and run the start-up test, once. As
 * gl-tri.c, $devdrawgl: unset or any value but 0 and off, Metal draws
 * if the test passes (every Mac GPU draws the window in place, so it
 * always pays); a leading v reports the test on stderr; 0 or off
 * (v0, voff), memdraw draws all;
 * nowin, a window's image is read back for the window (for comparing);
 * stats, what crossed between CPU and GPU, every 100 'T's.
 * $devdrawglmin and $devdrawglpoly as gl-tri.c's.
 */
int
mtlinit(void)
{
	char *s, *mn, *k;
	int verbose, i;

	if(inited)
		return on;
	inited = 1;
	s = getenv("devdrawgl");
	verbose = s != nil && s[0] == 'v';
	k = s == nil ? "" : s + verbose;
	if(strcmp(k, "0") == 0 || strcmp(k, "off") == 0)
		return 0;
	dev = (__bridge id<MTLDevice>)mtldevice();
	queue = (__bridge id<MTLCommandQueue>)mtlqueue();
	if(dev == nil || queue == nil){
		if(verbose)
			fprint(2, "devdraw: metal: no device\n");
		return 0;
	}
	ctxdepth = 0;
	acq();
	snprint(mtltest.renderer, sizeof mtltest.renderer, "%s", [[dev name] UTF8String]);
	maxtex = 16384;	/* every Metal GPU: Apple2 on, Mac2 */
	vmax = Vmax;
	if(!mkprogs()){
		fprint(2, "devdraw: metal: shaders do not compile\n");
		rel();
		return 0;
	}
	mkstates();

	memsynchook = mtlsync;
	memfreehook = mtlfree;
	memfillpolyhook = mtlfillpoly;
	memdischook = mtldisc;
	if((mn = getenv("devdrawglpoly")) != nil && atoi(mn) == 0)
		nobatch = 1;
	if(s != nil && strstr(s, "nowin") != nil)
		nowin = 1;
	if(s != nil && strstr(s, "stats") != nil)
		st.on = 1;
	if((mn = getenv("devdrawglmin")) != nil)
		hwgenmin = atoi(mn);
	on = 1;
	selftest();
	if(mtltest.coverage == 0)
		on = 0;
	mtltest.on = on;
	if(verbose){
		char buf[512], *p, *e;

		p = buf;
		e = buf + sizeof buf;
		p = seprint(p, e, "devdraw: metal: %s: %s; coverage %s",
			mtltest.renderer, on ? "on" : "off",
			mtltest.coverage == 2 ? "exact" : mtltest.coverage == 1 ? "exactly one" : "has gaps or double hits");
		for(i=0; i<Nz && mtltest.tier[i] != nil; i++)
			p = seprint(p, e, "; %s %s (worst %.2f of silver)", i == 0 ? "Z16" : i == 1 ? "Z24X8" : "ZAUTO",
				mtltest.tier[i], mtltest.worst[i]);
		if(mtltest.ctier != nil)
			p = seprint(p, e, "; bilinear by %s, sampler %s (worst %d)",
				samplersmooth ? "the sampler" : "the shader", mtltest.ctier, mtltest.bilinear);
		fprint(2, "%s\n", buf);
	}
	rel();
	return on;
}

int
hwtriangles(Memtriparam *p)
{
	int done;

	if(!mtlinit())
		return 0;
	acq();
	done = on && mdraw(p);
	maybesubmit();
	rel();
	if(st.on && ++st.ntri % 100 == 0){
		fprint(2, "devdraw: metal: 100 'T': %ld loads %lld KB, %ld read backs %lld KB, %ld waits %.1f ms, %ld flushes, %ld command buffers, GPU %.1f ms\n",
			st.nload, st.bload/1024, st.nread, st.bread/1024, st.nwait, st.twait/1e6, st.nflush, st.ncb, st.tgpu*1e3);
		memset(&st, 0, sizeof st);
		st.on = 1;
	}
	return done;
}
