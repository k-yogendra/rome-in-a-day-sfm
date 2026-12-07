"""A self-contained interactive 3D viewer for point clouds.

:func:`write_viewer` produces one HTML file with the cloud embedded and a few dozen lines of WebGL: no
libraries, no server, no network. Positions are stored as 16-bit integers and colours as bytes, nine bytes
per point, so half a million points fit in about six megabytes.
"""

import base64
import json

import numpy as np

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #121216; overflow: hidden; }
  canvas { width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; }
  .hud { position: fixed; left: 10px; padding: 1px 6px; border-radius: 5px; background: rgba(18, 18, 22, 0.7);
         color: #d8d8de; font: 13px/1.5 system-ui, sans-serif; pointer-events: none; }
  .hud:empty { display: none; }
  #title { top: 10px; font-size: 15px; font-weight: 600; }
  #hint { bottom: 10px; color: #8c8c96; }
  #note { top: 12px; left: auto; right: 10px; max-width: 48%; text-align: right; color: #8c8c96;
          pointer-events: auto; }
  #note a { color: #aab4f5; }
</style>
</head>
<body>
<canvas id="view"></canvas>
<div id="title" class="hud">__TITLE__ <span style="font-weight:400;color:#8c8c96">&middot; __SUBTITLE__</span></div>
<div id="note" class="hud">__NOTE__</div>
<div id="hint" class="hud">drag: rotate &middot; scroll or pinch: zoom &middot; shift-drag: pan &middot;
  + / &minus;: point size &middot; c: cameras</div>
<script>
const DATA = __DATA__;
const bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
const canvas = document.getElementById('view');
const gl = canvas.getContext('webgl', {antialias: false});

function program(vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
  }
  gl.linkProgram(p); return p;
}
const prog = program(
  `attribute vec3 pos; attribute vec3 col; uniform mat4 mvp; uniform vec3 origin; uniform float extent;
   uniform float size; uniform float fixedSize; varying vec3 v;
   void main() { gl_Position = mvp * vec4(origin + pos * extent, 1.0);
     gl_PointSize = fixedSize > 0.0 ? fixedSize : max(1.5, size / gl_Position.w); v = col; }`,
  `precision mediump float; varying vec3 v; void main() { gl_FragColor = vec4(v, 1.0); }`);
gl.useProgram(prog);
const loc = n => gl.getUniformLocation(prog, n);
const aPos = gl.getAttribLocation(prog, 'pos'), aCol = gl.getAttribLocation(prog, 'col');

function buffer(data) { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; }
const cloudPos = buffer(new Uint16Array(bytes(DATA.positions).buffer));
const cloudCol = buffer(bytes(DATA.colours));
const camPos = buffer(new Float32Array(bytes(DATA.cameras).buffer));

// orbit camera: z is up, the photographers stood on the -y side
// in a tall window the width is what limits the view, so start further away
let azimuth = 0.3, elevation = 0.25, target = [0, 0, 0];
let distance = DATA.distance * Math.max(1, 0.8 * innerHeight / innerWidth);
let pointSize = DATA.pointSize, showCameras = true, spinning = true;

function mul(a, b) { const o = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = a => { const n = Math.hypot(...a); return [a[0] / n, a[1] / n, a[2] / n]; };

function eyePosition() { const ce = Math.cos(elevation);
  return [target[0] + distance * Math.sin(azimuth) * ce, target[1] - distance * Math.cos(azimuth) * ce,
          target[2] + distance * Math.sin(elevation)]; }

function matrices() {
  const eye = eyePosition(), f = unit(sub(target, eye)), r = unit(cross(f, [0, 0, 1])), u = cross(r, f);
  const view = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0,
                                 -dot(r, eye), -dot(u, eye), dot(f, eye), 1]);
  const t = 1 / Math.tan(Math.PI / 8), near = distance / 50, far = distance * 50, a = canvas.width / canvas.height;
  const proj = new Float32Array([t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1,
                                 0, 0, 2 * far * near / (near - far), 0]);
  return {mvp: mul(proj, view), right: r, up: u, t};
}

function draw() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h); gl.clearColor(0.07, 0.07, 0.086, 1); gl.enable(gl.DEPTH_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const m = matrices();
  gl.uniformMatrix4fv(loc('mvp'), false, m.mvp);

  gl.uniform3fv(loc('origin'), DATA.origin); gl.uniform1f(loc('extent'), DATA.extent);
  gl.uniform1f(loc('size'), pointSize * h * m.t / 2); gl.uniform1f(loc('fixedSize'), 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, cloudPos); gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 3, gl.UNSIGNED_SHORT, true, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, cloudCol); gl.enableVertexAttribArray(aCol);
  gl.vertexAttribPointer(aCol, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.drawArrays(gl.POINTS, 0, DATA.count);

  if (showCameras && DATA.cameraCount) {
    gl.uniform3fv(loc('origin'), [0, 0, 0]); gl.uniform1f(loc('extent'), 1);
    gl.uniform1f(loc('fixedSize'), 5 * dpr);
    gl.bindBuffer(gl.ARRAY_BUFFER, camPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(aCol); gl.vertexAttrib3f(aCol, 1.0, 0.35, 0.21);
    gl.drawArrays(gl.POINTS, 0, DATA.cameraCount);
  }
  if (spinning) { azimuth = 0.45 * Math.sin(performance.now() / 4000); requestAnimationFrame(draw); }
}
const redraw = () => { if (!spinning) requestAnimationFrame(draw); };

// mouse and touch
const pointers = new Map(); let pinch = 0;
canvas.addEventListener('pointerdown', e => { spinning = false; canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]); pinch = 0; });
canvas.addEventListener('pointerup', e => { pointers.delete(e.pointerId); pinch = 0; });
canvas.addEventListener('pointermove', e => {
  if (!pointers.has(e.pointerId)) return;
  const [px, py] = pointers.get(e.pointerId), dx = e.clientX - px, dy = e.clientY - py;
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (pinch) distance *= pinch / d; pinch = d;
  } else if (e.shiftKey || e.buttons === 2) {
    const m = matrices(), k = distance / canvas.clientHeight * 0.8;
    for (let i = 0; i < 3; i++) target[i] += (-dx * m.right[i] + dy * m.up[i]) * k;
  } else {
    azimuth -= dx * 0.006; elevation = Math.max(-1.5, Math.min(1.5, elevation + dy * 0.006));
  }
  redraw();
});
canvas.addEventListener('wheel', e => { e.preventDefault(); spinning = false;
  distance *= Math.exp(e.deltaY * 0.0012); redraw(); }, {passive: false});
canvas.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('keydown', e => {
  if (e.key === '+' || e.key === '=') pointSize *= 1.25;
  if (e.key === '-') pointSize /= 1.25;
  if (e.key === 'c') showCameras = !showCameras;
  redraw();
});
window.addEventListener('resize', redraw);
requestAnimationFrame(draw);
</script>
</body>
</html>
"""


def write_viewer(path, points, colours, cameras=None, title="romesfm", max_points=400_000, point_size=0.003,
                 seed=0, note=""):
    """Save an interactive 3D view of a point cloud as a single HTML file.

    Args:
        points: (N, 3) positions, in a frame with z up and the scene near the origin
            (see :func:`romesfm.export.upright_frame`).
        colours: (N, 3) uint8.
        cameras: optional (M, 3) camera positions, drawn as orange markers.
        max_points: the cloud is randomly thinned to this many points.
        point_size: size of a point in world units.
        note: optional HTML shown in the top right corner, for example a credit line with a link.
    """
    points = np.asarray(points, dtype=np.float64)
    colours = np.asarray(colours, dtype=np.uint8)
    if len(points) > max_points:
        pick = np.sort(np.random.default_rng(seed).choice(len(points), max_points, replace=False))
        points, colours = points[pick], colours[pick]
    cameras = np.zeros((0, 3)) if cameras is None else np.asarray(cameras, dtype=np.float64)

    origin = points.min(axis=0) if len(points) else np.zeros(3)
    extent = float((points - origin).max()) if len(points) else 1.0
    quantised = np.round((points - origin) / max(extent, 1e-12) * 65535).astype("<u2")
    radius = float(np.quantile(np.linalg.norm(points, axis=1), 0.95)) if len(points) else 1.0

    data = {
        "count": len(points),
        "positions": base64.b64encode(quantised.tobytes()).decode("ascii"),
        "colours": base64.b64encode(colours.tobytes()).decode("ascii"),
        "origin": origin.tolist(),
        "extent": extent,
        "cameraCount": len(cameras),
        "cameras": base64.b64encode(cameras.astype("<f4").tobytes()).decode("ascii"),
        "distance": 2.6 * radius,
        "pointSize": point_size,
    }
    subtitle = f"{len(points):,} points" + (f", {len(cameras)} cameras" if len(cameras) else "")
    page = _PAGE.replace("__TITLE__", title).replace("__SUBTITLE__", subtitle).replace("__NOTE__", note)
    page = page.replace("__DATA__", json.dumps(data))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
