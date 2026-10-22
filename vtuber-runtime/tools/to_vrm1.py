"""Convierte un VRM 0.x en un VRM 1.0 sintetico para pruebas: gira la geometria 180 grados en Y (1.0 mira a +Z)
y reescribe las extensiones (humanoid, expresiones, MToon, SpringBone). Uso: to_vrm1.py entrada.vrm salida.vrm"""
import json
import struct
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
d = open(src, 'rb').read()
jl = struct.unpack('<I', d[12:16])[0]
j = json.loads(d[20:20 + jl])
bl = struct.unpack('<I', d[20 + jl:24 + jl])[0]
bin_off = 20 + jl + 8
bin_ = bytearray(d[bin_off:bin_off + bl])
R = np.array([-1, 1, -1, 1], dtype=np.float32)

# --- geometria: posiciones, normales y tangentes (incluidos los morph targets) ---
vec_acc = set()
for m in j['meshes']:
    for p in m['primitives']:
        for k in ('POSITION', 'NORMAL', 'TANGENT'):
            if k in p['attributes']:
                vec_acc.add(p['attributes'][k])
        for t in p.get('targets', []):
            for k in ('POSITION', 'NORMAL', 'TANGENT'):
                if k in t:
                    vec_acc.add(t[k])


def view(a, ncomp):
    bv = j['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    assert 'byteStride' not in bv
    return np.frombuffer(bin_, dtype=np.float32, count=a['count'] * ncomp, offset=off).reshape(a['count'], ncomp)


for ai in vec_acc:
    a = j['accessors'][ai]
    assert a['componentType'] == 5126 and 'sparse' not in a
    n = 3 if a['type'] == 'VEC3' else 4
    v = view(a, n)
    v[:, 0] *= -1
    v[:, 2] *= -1
    if 'min' in a:
        lo, hi = list(a['min']), list(a['max'])
        a['min'] = [-hi[0], lo[1], -hi[2]] + lo[3:]
        a['max'] = [-lo[0], hi[1], -lo[2]] + hi[3:]

ibm = set(s['inverseBindMatrices'] for s in j.get('skins', []) if 'inverseBindMatrices' in s)
for ai in ibm:
    a = j['accessors'][ai]
    v = view(a, 16).reshape(-1, 4, 4)  # [i][columna][fila]
    v *= (R[:, None] * R[None, :])[None]

for n in j['nodes']:
    assert 'matrix' not in n
    if 'translation' in n:
        t = n['translation']
        n['translation'] = [-t[0], t[1], -t[2]]
    if 'rotation' in n:
        q = n['rotation']
        n['rotation'] = [-q[0], q[1], -q[2], q[3]]

# --- extensiones ---
v0 = j['extensions'].pop('VRM')
mesh_node = {}
for i, n in enumerate(j['nodes']):
    if 'mesh' in n:
        mesh_node.setdefault(n['mesh'], i)

humanoid = {b['bone']: {'node': b['node']} for b in v0['humanoid']['humanBones']}
PRESET1 = {'a': 'aa', 'i': 'ih', 'u': 'ou', 'e': 'ee', 'o': 'oh', 'joy': 'happy', 'angry': 'angry', 'sorrow': 'sad', 'fun': 'relaxed',
           'blink': 'blink', 'blink_l': 'blinkLeft', 'blink_r': 'blinkRight', 'neutral': 'neutral', 'lookup': 'lookUp', 'lookdown': 'lookDown',
           'lookleft': 'lookLeft', 'lookright': 'lookRight'}
preset, custom = {}, {}
for g in v0['blendShapeMaster']['blendShapeGroups']:
    binds = [{'node': mesh_node[b['mesh']], 'index': b['index'], 'weight': b['weight'] / 100.0} for b in g.get('binds', []) if b['mesh'] in mesh_node]
    key = PRESET1.get(g.get('presetName', '').lower())
    if key and key not in preset:
        preset[key] = {'morphTargetBinds': binds}
    else:
        custom[g['name']] = {'morphTargetBinds': binds}
j['extensions']['VRMC_vrm'] = {
    'specVersion': '1.0',
    'meta': {'name': 'prueba 1.0 sintetica', 'version': '1', 'authors': ['test'], 'licenseUrl': 'https://vrm.dev/licenses/1.0/'},
    'humanoid': {'humanBones': humanoid},
    'expressions': {'preset': preset, 'custom': custom},
}

for i, m in enumerate(j['materials']):
    p = v0['materialProperties'][i]
    f, v, t = p['floatProperties'], p['vectorProperties'], p['textureProperties']
    mt = {'specVersion': '1.0'}
    if '_ShadeColor' in v:
        mt['shadeColorFactor'] = v['_ShadeColor'][:3]
    if '_ShadeTexture' in t:
        mt['shadeMultiplyTexture'] = {'index': t['_ShadeTexture']}
    mt['shadingShiftFactor'] = f.get('_ShadeShift', 0.0)
    mt['shadingToonyFactor'] = f.get('_ShadeToony', 0.9)
    mt['outlineWidthMode'] = ['none', 'worldCoordinates', 'screenCoordinates'][int(f.get('_OutlineWidthMode', 0))]
    mt['outlineWidthFactor'] = f.get('_OutlineWidth', 0.0) * 0.01
    if '_OutlineColor' in v:
        mt['outlineColorFactor'] = v['_OutlineColor'][:3]
    if '_RimColor' in v:
        mt['parametricRimColorFactor'] = v['_RimColor'][:3]
    mt['parametricRimFresnelPowerFactor'] = f.get('_RimFresnelPower', 1.0)
    mt['parametricRimLiftFactor'] = f.get('_RimLift', 0.0)
    mt['rimLightingMixFactor'] = f.get('_RimLightingMix', 0.0)
    if '_SphereAdd' in t:
        mt['matcapTexture'] = {'index': t['_SphereAdd']}
        mt['matcapFactor'] = [1.0, 1.0, 1.0]
    if '_RimTexture' in t:
        mt['rimMultiplyTexture'] = {'index': t['_RimTexture']}
    if '_UvAnimMaskTexture' in t:
        mt['uvAnimationMaskTexture'] = {'index': t['_UvAnimMaskTexture']}
    mt['uvAnimationScrollXSpeedFactor'] = f.get('_UvAnimScrollX', 0.0)
    mt['uvAnimationScrollYSpeedFactor'] = f.get('_UvAnimScrollY', 0.0)
    mt['uvAnimationRotationSpeedFactor'] = f.get('_UvAnimRotation', 0.0)
    m.setdefault('extensions', {})['VRMC_materials_mtoon'] = mt
    if '_EmissionColor' in v:
        m['emissiveFactor'] = v['_EmissionColor'][:3]
    if '_BumpMap' in t and 'normalTexture' not in m:
        m['normalTexture'] = {'index': t['_BumpMap']}

# SpringBone: cadenas desde cada hueso raiz siguiendo el primer hijo; el resto de hijos empiezan cadena propia
sec = v0['secondaryAnimation']
cols, cgroups = [], []
for g in sec.get('colliderGroups', []):
    idx = []
    for c in g['colliders']:
        o = c['offset']
        cols.append({'node': g['node'], 'shape': {'sphere': {'offset': [-o['x'], o['y'], -o['z']], 'radius': c['radius']}}})
        idx.append(len(cols) - 1)
    cgroups.append({'colliders': idx})
springs = []
for g in sec['boneGroups']:
    gd = g['gravityDir']

    def chain(n, out):
        out.append(n)
        kids = j['nodes'][n].get('children', [])
        if kids:
            chain(kids[0], out)
            for k in kids[1:]:
                yield_chains.append(k)

    for root in g['bones']:
        starts = [root]
        while starts:
            s0 = starts.pop()
            yield_chains = []
            out = []
            chain(s0, out)
            starts += yield_chains
            if len(out) < 2:
                continue
            springs.append({
                'joints': [{'node': n, 'hitRadius': g['hitRadius'], 'stiffness': g.get('stiffiness', g.get('stiffness', 1.0)),
                            'gravityPower': g['gravityPower'], 'gravityDir': [gd['x'], gd['y'], gd['z']], 'dragForce': g['dragForce']} for n in out],
                'colliderGroups': list(g.get('colliderGroups', [])),
            })
j['extensions']['VRMC_springBone'] = {'specVersion': '1.0', 'colliders': cols, 'colliderGroups': cgroups, 'springs': springs}
j['extensionsUsed'] = [e for e in j.get('extensionsUsed', []) if e != 'VRM'] + ['VRMC_vrm', 'VRMC_materials_mtoon', 'VRMC_springBone']

# --- escribir GLB ---
js = json.dumps(j, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_)
open(dst, 'wb').write(out)
print('springs', len(springs), 'expresiones', len(preset), '+', len(custom), 'colliders', len(cols))
