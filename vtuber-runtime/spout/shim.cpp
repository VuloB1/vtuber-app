// Puente C minimo sobre SpoutDX (Spout2, BSD-2) para enviar imagenes desde Rust.
#include "SpoutDirectX/SpoutDX/SpoutDX.h"

extern "C" {
void* vt_spout_new(const char* name, int rgba) {
	spoutDX* s = new spoutDX;
	s->SetSenderName(name);
	if (rgba) s->SetSenderFormat(DXGI_FORMAT_R8G8B8A8_UNORM);
	if (!s->OpenDirectX11()) { delete s; return nullptr; }
	return s;
}
int vt_spout_send(void* p, const unsigned char* px, unsigned w, unsigned h) {
	return static_cast<spoutDX*>(p)->SendImage(px, w, h);
}
void vt_spout_free(void* p) {
	spoutDX* s = static_cast<spoutDX*>(p);
	s->ReleaseSender();
	s->CloseDirectX11();
	delete s;
}
}
