#include <u.h>
#include <libc.h>
#include <draw.h>

/* Plan 9's draw device has a file to wait on; devdraw does not yet */
int
waitvblank(Display *d, Vblank *v)
{
	USED(d);
	USED(v);
	werrstr("the display's blanks are not known");
	return -1;
}
